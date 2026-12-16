import copy
import hashlib
import unittest

from data_prep.redistribute import exact_articles, repartition, validate


class RedistributionTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for split, count in (("train", 12), ("val", 2), ("test", 2)):
            for i in range(count):
                # Paired training records share a passage and source question.
                # They must remain together, even when moving to evaluation.
                group = i // 2
                context = f"Alice is in {split} article {group}."
                self.rows.append({"id": f"{split}-{i}", "split": split, "title": f"{split}-{group}",
                    "context": context, "context_id": hashlib.sha256(context.encode()).hexdigest(),
                    "question": "Who was involved, where was it, and when was it?",
                    "category": "1_answerable_2_unanswerable", "num_answerable": 1, "num_unanswerable": 2,
                    "answerability_mask": [True, False, False], "source_split": "original-provenance",
                    "subquestions": [{"source_id": f"{split}-{group}-{part}", "question": "Original?",
                        "answerable": part == 0, "answers": {"text": ["Alice"], "answer_start": [0]}
                        if part == 0 else {"text": [], "answer_start": []}} for part in range(3)]})
        self.sizes = {"train": 8, "val": 4, "test": 4}

    def test_exact_sizes_group_integrity_source_fidelity_and_reproducibility(self):
        result = repartition(self.rows, self.sizes, 42)
        self.assertEqual({split: len(rows) for split, rows in result.items()}, self.sizes)
        report = validate(result, self.rows, self.sizes)
        self.assertTrue(report["only_split_field_changed"])
        self.assertEqual(report["source_question_overlap"], 0)
        self.assertEqual(result, repartition(self.rows, self.sizes, 42))
        for split in ("val", "test"):
            self.assertTrue({row["id"] for row in self.rows if row["split"] == split}
                            <= {row["id"] for row in result[split]})

    def test_impossible_group_sizes_fail_without_splitting_articles(self):
        with self.assertRaisesRegex(ValueError, "whole-article"):
            exact_articles({"a": [1, 2], "b": [3, 4]}, 3, 42)
        with self.assertRaises(ValueError):
            repartition(self.rows, {"train": 10, "val": 3, "test": 3}, 42)

    def test_validator_rejects_annotation_changes_and_missing_records(self):
        result = repartition(self.rows, self.sizes, 42)
        changed = copy.deepcopy(result)
        changed["train"][0]["question"] = "An altered question?"
        with self.assertRaisesRegex(ValueError, "other than"):
            validate(changed, self.rows, self.sizes)
        changed = copy.deepcopy(result)
        changed["val"].pop()
        with self.assertRaises(ValueError):
            validate(changed, self.rows, self.sizes)


if __name__ == "__main__":
    unittest.main()
