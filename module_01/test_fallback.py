"""Автономные проверки маршрутизации, без сетевых вызовов и записи статистики."""

import io
import json
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import httpx
import llm_client as client


class FallbackTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"HF_API_KEY": "mock"}, clear=True))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.record = self.enterContext(patch.object(client.token_tracker, "record"))
        self.primary = self.enterContext(patch.object(client, "call_gigachat"))
        self.primary.side_effect = TimeoutError("приватные данные основного запроса")
        self.transport = self.enterContext(patch.object(httpx.HTTPTransport, "handle_request"))
        self.transport.return_value = httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 1, "model": "mock",
            "choices": [{
                "index": 0, "finish_reason": "stop",
                "message": {"role": "assistant", "content": "Тестовый ответ"},
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        })

    def test_primary_success_skips_backup(self):
        self.primary.side_effect = None
        self.primary.return_value = {"answer": "Основной ответ"}
        result, provider, latency = client.ask_llm("Вопрос")
        self.assertEqual((provider, result["answer"]), ("GigaChat", "Основной ответ"))
        self.assertGreaterEqual(latency, 0)
        self.transport.assert_not_called()

    def test_timeout_preserves_question_role_and_usage(self):
        result, provider, _ = client.ask_llm("Проверить запись")
        self.assertEqual(provider, "HuggingFace")
        self.primary.assert_called_once_with("Проверить запись")
        self.transport.assert_called_once()
        request = self.transport.call_args.args[0]
        self.assertEqual(str(request.url), "https://router.huggingface.co/v1/chat/completions")
        body = json.loads(request.content)
        self.assertEqual(body["messages"], [
            {"role": "system", "content": client.SYSTEM_PROMPT},
            {"role": "user", "content": "Проверить запись"},
        ])
        self.assertEqual(body["temperature"], client.TEMPERATURE)
        self.assertEqual(body["max_tokens"], client.MAX_TOKENS)
        self.assertEqual(result["total_tokens"], 15)
        self.assertEqual(result["finish_reason"], "stop")
        self.record.assert_called_once_with("HuggingFace", 10, 5)
        self.assertNotIn("приватные данные", self.output.getvalue())

    def test_unknown_exception_also_triggers_backup(self):
        self.primary.side_effect = RuntimeError("приватные данные")
        self.assertEqual(client.main(), 0)
        self.assertIn("[HuggingFace]", self.output.getvalue())
        self.assertNotIn("приватные данные", self.output.getvalue())

    def test_both_fail_once_and_logs_do_not_leak_headers(self):
        self.primary.side_effect = client.ResponseError("url", 401, b"private", {"x": "private"})
        self.transport.return_value = httpx.Response(402, json={"error": "private"})
        self.assertEqual(client.main(), 1)
        self.primary.assert_called_once()
        self.transport.assert_called_once()
        self.record.assert_not_called()
        text = self.output.getvalue()
        self.assertIn("HTTP 401", text)
        self.assertIn("HTTP 402", text)
        self.assertNotIn("private", text)
        self.assertNotIn("ответил за", text)

    def test_missing_backup_key_stops_before_request(self):
        with patch.dict(os.environ, HF_API_KEY=""):
            self.assertEqual(client.main(), 1)
        self.transport.assert_not_called()
        self.record.assert_not_called()

    def test_elapsed_time_includes_both_attempts(self):
        with patch.object(client, "time") as clock, patch.object(client, "call_huggingface"):
            clock.time.side_effect = [10.0, 13.25]
            _, provider, latency = client.ask_llm("Вопрос")
        self.assertEqual((provider, latency), ("HuggingFace", 3.25))
