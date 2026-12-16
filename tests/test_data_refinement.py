import copy
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from data_prep.refine import CATEGORIES, EFFORT, MODEL, balanced_sample, export_dataset, validate_records
from inference.common import load_data


class DataRefinementTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "train.jsonl"
        self.rows = []
        for category in CATEGORIES:
            count = int(category[0])
            for index in range(12):
                context = f'Passage {index}: Alice found three coins, near "Paris".\nThe date is missing.'
                mask = [i < count for i in range(3)]
                self.rows.append({
                    "id": f"{category}-{index}", "split": "train", "refined": False,
                    "source_dataset": "rajpurkar/squad_v2", "source_revision": "fixture",
                    "source_split": "train", "title": f"Article {index}",
                    "context": context, "context_id": hashlib.sha256(context.encode()).hexdigest(),
                    "question": "1. Who?\n2. Where?\n3. When?", "category": category,
                    "answerability_mask": mask, "num_answerable": count, "num_unanswerable": 3-count,
                    "abstention_type": "none" if count==3 else "full" if count==0 else "partial",
                    "subquestions": [{"source_id": f"{category}-{index}-{i}", "question": f"Question {i}?",
                                      "answerable": flag,
                                      "answers": {"text": ["Alice"], "answer_start": [context.index("Alice")]}
                                      if flag else {"text": [], "answer_start": []}}
                                     for i, flag in enumerate(mask)],
                })
        self.source.write_text("\n".join(json.dumps(row) for row in self.rows) + "\n")

    def tearDown(self):
        self.temp.cleanup()

    def refined(self, originals):
        records = copy.deepcopy(originals)
        for index, row in enumerate(records, 1):
            row.update({"sample_id": f"PA8-{index:03d}", "original_question": row["question"],
                        "question": "Who found it, where was it found, and when?", "refined": True,
                        "refinement": {"model": MODEL, "reasoning_effort": EFFORT}})
        return records

    def test_balanced_reproducible_sample_has_distinct_passages(self):
        selected, metadata = balanced_sample(self.source, 8, 42)
        self.assertEqual(Counter(row["category"] for row in selected), dict.fromkeys(CATEGORIES, 2))
        self.assertEqual(len({row["context_id"] for row in selected}), 8)
        self.assertEqual((selected, metadata), balanced_sample(self.source, 8, 42))
        self.assertNotEqual(selected, balanced_sample(self.source, 8, 43)[0])

    def test_excludes_pilot_passages_across_all_categories(self):
        selected, _ = balanced_sample(self.source, 8, 42, [self.rows[0]])
        self.assertNotIn(self.rows[0]["context_id"], {row["context_id"] for row in selected})

    def test_invalid_size_and_insufficient_contexts_fail(self):
        for count in (0, 7, 100):
            with self.assertRaises(ValueError):
                balanced_sample(self.source, count, 42)

    def test_validator_rejects_changed_gold_and_wrong_model(self):
        originals, _ = balanced_sample(self.source, 8, 42)
        records = self.refined(originals)
        records[0]["subquestions"][0]["question"] = "Altered source request?"
        with self.assertRaisesRegex(ValueError, "source context"):
            validate_records(records, originals)
        records = self.refined(originals)
        records[0]["refinement"]["model"] = "gpt-6.1-sol"
        with self.assertRaisesRegex(ValueError, "Incorrect refinement model"):
            validate_records(records, originals)

    def test_complete_json_export_preserves_data_and_omits_internal_fields(self):
        originals, _ = balanced_sample(self.source, 8, 42)
        records = self.refined(originals)
        path, validation = export_dataset(self.root / "export", records, originals)
        complete = json.loads(path.read_text())
        self.assertEqual(validation["examples"], 8)
        self.assertEqual(load_data(path), complete)
        self.assertEqual([row["id"] for row in complete], [row["id"] for row in originals])
        removed = {"question_format", "refined", "sample_id", "refinement_review_status", "refinement", "original_question"}
        for row, original in zip(complete, originals):
            self.assertTrue(removed.isdisjoint(row))
            self.assertEqual(row["subquestions"], original["subquestions"])
            self.assertEqual(row["context"], original["context"])
            self.assertEqual(row["answerability_mask"], original["answerability_mask"])
            self.assertEqual(row["question"], "Who found it, where was it found, and when?")


if __name__ == "__main__":
    unittest.main()
