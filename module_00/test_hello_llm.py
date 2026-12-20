"""Проверки режимов запуска без сети, ключей и расхода токенов."""

import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
from openai import APIStatusError

import hello_llm


class ProviderTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.giga = self.enterContext(patch.object(hello_llm, "call_gigachat"))
        self.hf = self.enterContext(patch.object(hello_llm, "call_huggingface"))
        self.giga.return_value = {"answer": "Первый ответ", "tokens": 12, "latency": 0.3}
        self.hf.return_value = {"answer": "Второй ответ", "tokens": 21, "latency": 0.5}
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def test_only_gigachat(self):
        self.assertEqual(hello_llm.main(gigachat_only=True), 0)
        self.giga.assert_called_once_with(hello_llm.QUESTION)
        self.hf.assert_not_called()
        self.assertIn("Первый ответ", self.output.getvalue())

    def test_gigachat_failure_does_not_enable_hf(self):
        self.giga.side_effect = ValueError()
        self.assertEqual(hello_llm.main(gigachat_only=True), 1)
        self.hf.assert_not_called()

    def test_comparison(self):
        self.assertEqual(hello_llm.main(), 0)
        self.giga.assert_called_once_with(hello_llm.QUESTION)
        self.hf.assert_called_once_with(hello_llm.QUESTION)
        text = self.output.getvalue()
        self.assertIn("Токены: 12", text)
        self.assertIn("Токены: 21", text)
        self.assertIn("Итог:", text)

    def test_payment_required_preserves_first_answer(self):
        request = httpx.Request("POST", "https://example.invalid/")
        self.hf.side_effect = APIStatusError(
            "скрытые данные",
            response=httpx.Response(402, request=request),
            body=None,
        )
        with patch.dict(os.environ, HF_API_KEY="mock"):
            self.assertEqual(hello_llm.main(), 1)
        self.hf.assert_called_once()
        text = self.output.getvalue()
        self.assertIn("Первый ответ", text)
        self.assertIn("HTTP 402", text)
        self.assertNotIn("скрытые данные", text)
        self.assertNotIn("Итог:", text)
