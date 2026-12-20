"""Проверки фильтра и предупреждения о слабом сходстве без запуска модели."""
import io
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import Mock, patch

import vector_store as store


class SearchTests(unittest.TestCase):
    def test_filter(self):
        client, model = Mock(), Mock()
        model.encode.return_value.tolist.return_value = [0.2, 0.3]
        store.search(client, model, "проверка", "promtech")
        self.assertIsNone(client.query_points.call_args.kwargs["query_filter"])
        store.search(client, model, "проверка", "promtech", doc_type="регламент")
        params = client.query_points.call_args.kwargs
        self.assertEqual(params["limit"], 3)
        clause, = params["query_filter"].must
        self.assertEqual((clause.key, clause.match.value), ("type", "регламент"))

    def test_threshold(self):
        payload = {"doc_id": "Тест", "type": "регламент", "page": 1, "section": None, "chunk_no": 1}
        for score in [0.499, 0.5, 0.739]:
            output = io.StringIO()
            with patch.object(store, "MIN_SCORE", 0.5), redirect_stdout(output):
                store.show([SimpleNamespace(payload=payload, score=score)], "тест")
            self.assertEqual("ниже порога" in output.getvalue(), score < 0.5)
