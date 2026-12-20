import unittest

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

import rag_lcel as dialog


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.pair = [HumanMessage(content="НМ-205"), AIMessage(content="Насос")]

    def test_window_does_not_mutate_input(self):
        items = self.pair * 5
        copy = list(items)
        self.assertEqual(dialog.trim_history(items), items[-6:])
        self.assertEqual(dialog.trim_history(items, 5), items[-4:])
        self.assertEqual(dialog.trim_history(items, 0), [])
        self.assertEqual(items, copy)
        self.assertIsNot(dialog.trim_history(self.pair), self.pair)

    def test_drop_leading_answers(self):
        orphan = self.pair[1]
        self.assertEqual(dialog.trim_history([orphan, orphan, *self.pair]), self.pair)
        self.assertEqual(dialog.trim_history([orphan]), [])

    def test_first_question_needs_no_model(self):
        result = dialog.dialog_step(dialog.DIALOG[0], [], None)
        self.assertEqual(result["standalone"], dialog.DIALOG[0])
        self.assertIn("INC-2026-001", result["sources"])

    def test_condense_uses_window(self):
        def chat(prompt):
            messages = prompt.to_messages()
            self.assertEqual(messages[1:-1], self.pair * 3)
            self.assertEqual(messages[-1].content, dialog.DIALOG[1])
            return "  Какая производительность у насоса НМ-205?  "

        result = dialog.dialog_step(dialog.DIALOG[1], self.pair * 6, RunnableLambda(chat))
        self.assertEqual(result["standalone"], "Какая производительность у насоса НМ-205?")
        self.assertIn("CARD-НМ-205", result["sources"])
