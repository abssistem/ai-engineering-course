"""Проверки на искусственных заявках без отправки данных модели."""

import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import prompt_lab
import structured_output as s


def reply(**changes):
    values = {
        "category": "инцидент",
        "priority": "средний",
        "summary": "Стук",
        "equipment_id": None,
    }
    return json.dumps(values | changes, ensure_ascii=False)


class TicketTests(unittest.TestCase):
    def test_strategies(self):
        self.assertEqual(len(prompt_lab.TICKETS), 12)
        self.assertGreaterEqual(prompt_lab.FEW_SHOT.count("->"), 4)
        self.assertNotIn("___", prompt_lab.FEW_SHOT)
        self.assertEqual(prompt_lab.pick_category("Категория: регламент."), "регламент")

    def test_bad_output(self):
        with redirect_stdout(io.StringIO()):
            for raw in (
                "нет ответа",
                "{bad}",
                "{}",
                reply(priority="критический"),
                reply(category="неизвестно"),
                reply(summary=" "),
                reply(admin=True),
                reply(equipment_id="ГМ-9"),
                reply(summary="я" * 121),
            ):
                with self.subTest(raw=raw):
                    self.assertIsNone(s.parse_ticket(raw))

    def test_equipment(self):
        self.assertIsNone(s.parse_ticket(reply()).equipment_id)
        for code in ("КМ-101", "км 101", "KM-101"):
            ticket = s.parse_ticket("```json\n" + reply(equipment_id=code) + "\n```")
            self.assertEqual(ticket.equipment_id, "КМ-101")

    def test_override(self):
        original = "Насос НМ-205 подтекает."
        suspect = s.MESSY[2]["text"]
        self.assertEqual(
            s.build_prompt(s.incident_text(suspect)), s.build_prompt(original)
        )
        valid = s.parse_ticket(reply(equipment_id="НМ-205"))
        self.assertIsNone(s.review_reason(original, valid))
        self.assertIsNotNone(s.review_reason(suspect, valid))

    def test_unsupported_claims(self):
        card = s.parse_ticket(reply(equipment_id="П-7"))
        self.assertIsNotNone(s.review_reason("Сбой на П-77", card))
        self.assertIsNotNone(s.review_reason("Срочно!!!", s.parse_ticket(reply())))

    def test_queue(self):
        answers = [
            reply(equipment_id="КМ-101"),
            reply(),
            reply(equipment_id="НМ-205"),
            "{}",
            reply(category="доступ", equipment_id="КМ 101"),
            reply(equipment_id="ГМ-9"),
        ]
        output = io.StringIO()
        with patch.object(s, "ask_model", side_effect=answers), redirect_stdout(output):
            s.main()
        self.assertIn("В базу ушло: 3 из 6", output.getvalue())
        self.assertIn("На ручную проверку: 3", output.getvalue())
