"""Проверка цепочки на локальных ответах модели без ключей и сети."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

import simple_chain as sc


class ChainTests(unittest.TestCase):
    def test_parser(self):
        for text, expected in (
            ("«ДОСТУП».", "доступ"),
            ("Документация или регламент", "документация"),
            ("Сначала регламент. Категория: ИНЦИДЕНТ!", "инцидент"),
            ("Это не регламент, а инцидент", "инцидент"),
            ("недоступно", "не определено"),
            ("", "не определено"),
        ):
            with self.subTest(response=text):
                self.assertEqual(sc.pick_category(text), expected)

    def test_all_five_cards(self):
        cases = [
            ("инцидент", "специалисту", None),
            ("регламент", "ответ", "REGL-GEN-01"),
            ("документация", "ответ", "CARD-НМ-205"),
            ("доступ", "специалисту", None),
            ("регламент", "специалисту", None),
        ]
        for req, (label, action, source) in zip(sc.REQUESTS, cases, strict=True):
            with self.subTest(request=req["id"]):
                replies = iter([label, "Учебный ответ"])
                prompts = []

                def chat(prompt, prompts=prompts, replies=replies):
                    prompts.append(prompt.to_string())
                    return AIMessage(content=next(replies))

                chain = sc.build_full_chain(RunnableLambda(chat))
                result = chain.invoke({"question": req["text"]})
                self.assertEqual(set(result), {"category", "sources", "answer", "action"})
                self.assertEqual(result["category"], label)
                self.assertEqual(result["action"], action)
                self.assertEqual(len(prompts), 2 if label in sc.ANSWER_PROMPTS else 1)
                self.assertTrue(all(req["text"] in p for p in prompts))
                if source:
                    self.assertIn(source, result["sources"][0])
                else:
                    self.assertEqual(result["sources"], [])

    def test_unknown_does_not_invoke_search_or_generation(self):
        search = Mock(side_effect=AssertionError)
        result = sc.route_answer({"category": "не определено"}, None, search=search)
        self.assertEqual(result["action"], "специалисту")
        self.assertEqual(result["sources"], [])
        search.assert_not_called()

    def test_real_search_refusal(self):
        refusal = "В базе нет данных по этому вопросу."
        adapter = SimpleNamespace(
            rag_assistant=SimpleNamespace(REFUSAL_TEXT=refusal),
            answer=lambda _: {"answer": refusal, "sources": ["irrelevant"]},
        )
        with patch.dict(sys.modules, {"rag_adapter": adapter}):
            card = sc.rag_node({"category": "регламент", "question": "?"}, search=sc.live_search)
        self.assertEqual(card["action"], "специалисту")
        self.assertEqual(card["sources"], [])

    def test_hr_is_optional(self):
        self.assertEqual(sc.pick_category("кадры"), "не определено")
        replies = iter(["кадры"])
        chain = sc.build_full_chain(RunnableLambda(lambda _: next(replies)), hr=True)
        result = chain.invoke({"question": sc.REQUESTS[-1]["text"]})
        self.assertEqual(result["category"], "кадры")
        self.assertIn("отдел кадров", result["answer"])
        self.assertEqual(result["action"], "ответ")
