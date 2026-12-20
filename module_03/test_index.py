"""Контроль граничных случаев и метаданных фрагментов."""
import unittest

import ingestion as index


class ChunkTests(unittest.TestCase):
    def test_examples(self):
        text = "абвгд" * 100
        self.assertEqual(list(map(len, index.chunk_text(text, 200, 50))), [200, 200, 200, 50])
        self.assertEqual("".join(index.chunk_text(text, 200, 0)), text)
        self.assertEqual(index.chunk_text("насос", 200, 50), ["насос"])
        self.assertEqual(index.chunk_text(" \t\n", 2, 1), [])
        self.assertEqual(index.chunk_text("", 50, 25), [])

    def test_invalid_window(self):
        for size, overlap in ((0, 0), (2, 2), (3, 4), (5, -1)):
            with self.assertRaises(ValueError):
                index.chunk_text("test", size, overlap)

    def test_chunks(self):
        chunks = index.build_chunks(index.load_records())
        self.assertEqual(len(chunks), len({chunk["id"] for chunk in chunks}))
        left, right = [chunk["payload"] for chunk in chunks
                       if chunk["payload"]["doc_id"] == "EXT-FNP-461"
                       and chunk["payload"]["page"] == 2][:2]
        self.assertEqual(right["chunk_no"], left["chunk_no"] + 1)
        if index.OVERLAP:
            self.assertEqual(left["text"][-index.OVERLAP:], right["text"][:index.OVERLAP])
