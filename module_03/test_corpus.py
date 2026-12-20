"""Автономные проверки парсера и контрольной сборки занятия 5."""
import unittest

import corpus_loader as loader
import generate_corpus as gen
import parse_documents as pdf


class CorpusTests(unittest.TestCase):
    def test_cleanup(self):
        raw = "  первая   строка \t\n \n \n\n вторая\tстрока "
        cleaned = pdf.clean_text(raw)
        self.assertEqual(cleaned, "первая строка\n\nвторая строка")
        self.assertEqual(pdf.clean_text(cleaned), cleaned)

    def test_layer_boundary(self):
        self.assertFalse(pdf.has_text_layer("", 0))
        self.assertFalse(pdf.has_text_layer("x" * 399, 2))
        self.assertTrue(pdf.has_text_layer("x" * 400, 2))

    def test_array(self):
        for bad in ("{}", "нет данных", "[1,]"):
            self.assertIsNone(gen.extract_json_array(bad))
        self.assertEqual(gen.extract_json_array("Ответ [1,2]"), [1, 2])
        self.assertEqual(gen.extract_json_array('```json\n[{"a":[1]}]\n```'), [{"a": [1]}])

    def test_registry(self):
        for value in ("KM-101", "км 101", "КМ-101"):
            self.assertEqual(gen.validate_equipment_id(value), "КМ-101")
        self.assertIsNone(gen.validate_equipment_id("ГМ-9"))

    def test_documents(self):
        for folder in ("corpus", "corpus_my"):
            with self.subTest(folder=folder):
                docs = [loader.load_document(path) for path in (gen.DATA_DIR / folder).glob("*.json")]
                self.verify_documents(docs)

    def verify_documents(self, docs):
        self.assertEqual(len({d["doc_id"] for d in docs}), 28)
        self.assertEqual(sum(len(d["records"]) for d in docs if d["doc_id"].startswith("EXT-")), 118)
        self.assertEqual({d["equipment"][0] for d in docs if d["doc_id"].startswith("CARD-")},
                         set(gen.REGISTRY_LOOKUP.values()))
        for doc in docs:
            self.assertTrue(set(doc["equipment"]) <= set(gen.REGISTRY_LOOKUP.values()))
            path = gen.DATA_DIR / doc["source_file"]
            if path.name == "ext_gost32601.pdf" and not path.exists():
                continue
            self.assertEqual(doc["sha256"], gen.sha256(path))
