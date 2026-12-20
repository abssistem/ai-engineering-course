"""Проверка правил и фактических вызовов LCEL без сетевых обращений."""

import unittest
from unittest.mock import Mock

from langchain_core.runnables import RunnableLambda

import multi_chain as router


class RouterTests(unittest.TestCase):
    def test_registry(self):
        for question in ("KM-101", "«км-101»", "Что с КТ-500.2?"):
            self.assertTrue(router.mentions_equipment(question))
        self.assertFalse(router.mentions_equipment("КМ-1011"))

    def test_control_set(self):
        self.assertEqual(len(router.CASES), 20)
        misses = []
        for case in router.CASES:
            text = case["question"]
            if router.route_for(text) != case["route"]:
                misses.append(text)
            self.assertEqual(router.route_for(text, precise=True), case["route"], text)
        self.assertEqual(misses, ["Где купить газету у проходной?"])

    def test_precise_distinguishes_newspaper_from_gas(self):
        for text in (
            "Пахнет газом",
            "Загазованность!",
            "Рядом с газетами дым",
            "Газ у газет",
        ):
            self.assertEqual(router.classify(text, precise=True), "safety")
        self.assertEqual(
            router.classify("Где киоск с газетами?", precise=True), "general"
        )

    def test_human_and_clarify_branches_never_call_model(self):
        model = Mock(side_effect=AssertionError("лишний вызов"))
        chain = router.build_router_chain(RunnableLambda(lambda prompt: model(prompt)))
        for text, route, answer in (
            (
                "Искрит датчик у насоса KM-101",
                "safety -> человеку",
                router.SAFETY_ANSWER,
            ),
            ("  ?  ", "уточнить", router.CLARIFY_ANSWER),
        ):
            self.assertEqual(
                chain.invoke({"question": text}), {"route": route, "answer": answer}
            )
        model.assert_not_called()

    def test_generation_routes(self):
        model = Mock(return_value="Черновик")
        chain = router.build_router_chain(
            RunnableLambda(lambda prompt: model(prompt.to_string()))
        )
        for text, route, marker in (
            ("KM-101 шумит", "technical", "технический специалист"),
            ("Где столовая?", "general", "помощник сотрудников"),
        ):
            result = chain.invoke({"question": text})
            self.assertEqual(result, {"route": route, "answer": "Черновик"})
            self.assertIn(marker, model.call_args.args[0])
            self.assertIn(text, model.call_args.args[0])
        self.assertEqual(model.call_count, 2)
