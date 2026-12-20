"""Контракт ассистента, без сети, индекса и загрузки весов."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import rag_assistant as rag


def hit(score, page=None):
    return SimpleNamespace(
        score=score,
        payload={
            "doc_id": "TEST",
            "section": "2.1",
            "page": page,
            "text": "Проверяемый факт\nВторая строка",
        },
    )


class RagTests(unittest.TestCase):
    def test_context(self):
        context = rag.format_context([hit(0.9), hit(0.8, 24)])
        self.assertEqual(
            context,
            "[1] Источник: TEST, раздел 2.1\nПроверяемый факт\nВторая строка\n\n"
            "[2] Источник: TEST, стр. 24\nПроверяемый факт\nВторая строка",
        )
        self.assertEqual(rag.format_context([]), "")

    def test_prompt(self):
        rules, data = rag.build_prompt("Какой срок?", "Текст документа")
        self.assertEqual([rules["role"], data["role"]], ["system", "user"])
        self.assertIn(rag.REFUSAL_TEXT, rules["content"])
        self.assertIn("[doc_id, место]", rules["content"])
        self.assertIn("Какой срок?", data["content"])
        self.assertIn("Текст документа", data["content"])

    def test_no_model_calls_below_gate(self):
        with patch.object(rag, "ask_model") as ask:
            for hits in ([], [hit(0.499)]):
                with patch.object(rag, "search", return_value=hits):
                    result = rag.answer(None, None, "Вопрос", "promtech")
                self.assertEqual(result["answer"], rag.REFUSAL_TEXT)
                self.assertEqual(result["refused_by"], "score")
                self.assertEqual(result["sources"], [])
            ask.assert_not_called()

    def test_exact_threshold(self):
        with (
            patch.object(rag, "search", return_value=[hit(0.5)]),
            patch.object(
                rag, "ask_model", return_value="Факт [TEST, раздел 2.1]"
            ) as ask,
        ):
            result = rag.answer(None, None, "Вопрос", "promtech")
            ask.assert_called_once()
            self.assertEqual(result["sources"], ["TEST"])
            self.assertIsNone(result["refused_by"])

    def test_numbered_citation(self):
        hits = [hit(0.9), hit(0.8, 24)]
        self.assertEqual(rag.resolve_references("Факт [2, doc_2]", hits), "Факт [TEST, стр. 24]")
        for raw in ("[0]", "[3]", "[1, doc_2]", "Без ссылки", rag.REFUSAL_TEXT):
            self.assertEqual(rag.resolve_references(raw, hits), raw)

    def test_number_with_location(self):
        hits = [hit(0.9)]
        for raw in ("[1, doc_id]", "[1, раздел 2.1]"):
            self.assertEqual(rag.resolve_references(raw, hits), "[TEST, раздел 2.1]")
        wrong = "[1, раздел 2.2]"
        self.assertEqual(rag.resolve_references(wrong, hits), wrong)

    def test_added_questions(self):
        self.assertEqual(rag.resolve_question_id("12")["expected"], ["CARD-НМ-205"])
        self.assertFalse(rag.resolve_question_id("q13")["in_corpus"])
        self.assertIsNone(rag.resolve_question_id("q999"))
