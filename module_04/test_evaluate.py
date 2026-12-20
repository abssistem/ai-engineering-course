"""Детерминированные проверки разметки, судьи и восстановления индекса."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import evaluate_rag as ev


class EvaluationTests(unittest.TestCase):
    def test_classification(self):
        for inside, text, sources, expected in (
            (False, ev.REFUSAL_TEXT, [], "ok"),
            (False, "Любой ответ", [], "hallucination"),
            (True, ev.REFUSAL_TEXT, [], "over_refusal"),
            (True, "15 бар", ["Z"], "retrieval_error"),
            (True, "16 бар", ["B"], "generation_error"),
            (True, "15 БАР", ["B"], "ok"),
        ):
            with self.subTest(expected=expected, inside=inside):
                question = {
                    "in_corpus": inside,
                    "expected": ["A", "B"],
                    "must_contain": "15 бар",
                }
                result = {"answer": text, "sources": sources}
                self.assertEqual(ev.classify(question, [], result), expected)

    def test_judge_input_and_output(self):
        report = {
            "answer_relevance": "high",
            "context_relevance": "low",
            "answer_faithfulness": "medium",
            "overall_verdict": "mixed",
            "reason": "Недостаточно данных",
        }
        raw = "```json\n" + json.dumps(report) + "\n```"
        with patch.object(ev, "ask_model", return_value=raw) as ask:
            self.assertEqual(ev.llm_judge("вопрос", "фрагмент", "ответ"), report)
        system, user = ask.call_args.args[0]
        self.assertEqual(system["content"], ev.JUDGE_SYSTEM)
        self.assertEqual(user["role"], "user")
        for value in ("вопрос", "фрагмент", "ответ"):
            self.assertIn(value, user["content"])

    def test_judge_bad_output(self):
        for response in ("нет", "{}", "[]", '{"overall_verdict": "ok"}'):
            with patch.object(ev, "ask_model", return_value=response):
                self.assertEqual(ev.llm_judge("", "", "")["overall_verdict"], "error")
        with patch.object(ev, "ask_model", side_effect=RuntimeError("private header")):
            result = ev.llm_judge("", "", "")
            self.assertEqual(result["overall_verdict"], "error")
            self.assertNotIn("private header", result["reason"])

    def test_latest_date_wins_without_resorting(self):
        def hit(code, date, score):
            return SimpleNamespace(payload={"doc_id": code, "date": date}, score=score)

        old = hit("A-OLD", "2022-05-14", 0.97)
        other = hit("B", "", 0.88)
        new = hit("A", "2024-01-10", 0.81)
        self.assertEqual(ev.resolve_conflicts([old, other, new]), [other, new])
        self.assertEqual(ev.resolve_conflicts([new, old]), [new])
        self.assertEqual(ev.resolve_conflicts([]), [])
        self.assertEqual(new.score, 0.81)

    def test_sweep_counts_only_questions_from_corpus(self):
        data = {
            "_rows": [
                {
                    "in_corpus": True,
                    "markup": "generation_error",
                    "judgment": {"overall_verdict": "ok"},
                },
                {
                    "in_corpus": False,
                    "markup": "ok",
                    "judgment": {"overall_verdict": "refusal_ok"},
                },
            ],
            "judge": {"ok": 1, "refusal_ok": 1},
        }
        with (
            patch.object(ev, "CHUNK_COMBOS", [(400, 0)]),
            patch.object(
                ev.ingestion, "build_index", return_value=({"chunks": 7}, [])
            ) as build,
            patch.object(ev, "run_eval", return_value=data),
            redirect_stdout(io.StringIO()),
        ):
            rows = ev.sweep_chunking(None, None, "test")
            self.assertEqual(rows, [(400, 0, 7, 0, 1, 1, 0)])
            self.assertEqual(build.call_count, 2)

    def test_sweep_restores_defaults_after_failure(self):
        calls = []

        def build(*_):
            calls.append((ev.ingestion.CHUNK_SIZE, ev.ingestion.OVERLAP))
            return {"chunks": 10}, []

        with (
            patch.object(ev.ingestion, "build_index", side_effect=build),
            patch.object(ev, "run_eval", side_effect=RuntimeError("interrupted")),
            self.assertRaises(RuntimeError),
            redirect_stdout(io.StringIO()),
        ):
            ev.sweep_chunking(None, None, "test")
        self.assertEqual(calls, [ev.CHUNK_COMBOS[0], (600, 150)])

    def test_conflict_cleanup_after_failure(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(ev, "CORPUS_DIR", Path(folder)),
            patch.object(ev.ingestion, "build_index") as build,
            patch.object(ev, "search", side_effect=RuntimeError("interrupted")),
            redirect_stdout(io.StringIO()),
        ):
            with self.assertRaises(RuntimeError):
                ev.demo_conflict(None, None, "test")
            self.assertEqual(build.call_count, 2)
            self.assertFalse(list(Path(folder).iterdir()))

    def test_judge_retries_only_invalid_schema(self):
        valid = {
            "answer_relevance": "high",
            "context_relevance": "low",
            "answer_faithfulness": "high",
            "overall_verdict": "refusal_ok",
            "reason": "Нет подходящих фрагментов",
        }
        bad = json.dumps({**valid, "answer_relevance": "unknown"})
        with patch.object(ev, "ask_model", side_effect=[bad, json.dumps(valid)]) as ask:
            self.assertEqual(ev.llm_judge("вопрос", "текст", "отказ"), valid)
            self.assertEqual(ask.call_count, 2)
            self.assertNotIn("unknown", ask.call_args.args[0][-1]["content"])
        with patch.object(ev, "ask_model", return_value=bad) as ask:
            self.assertEqual(ev.llm_judge("", "", "")["overall_verdict"], "error")
            self.assertEqual(ask.call_count, 2)
        with patch.object(ev, "ask_model", side_effect=RuntimeError) as ask:
            self.assertEqual(ev.llm_judge("", "", "")["overall_verdict"], "error")
            ask.assert_called_once()
