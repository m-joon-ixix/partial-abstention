import copy
import unittest

from data_prep.build import build, make_candidates, validate


def fixture():
    source = {"train": [], "validation": []}
    for split, passage_count in (("train", 16), ("validation", 4)):
        for index in range(passage_count):
            # Two passages per article exercise grouping beyond exact passages.
            title = f"{split}-article-{index // 2}"
            context = f"{split} passage {index}: Alice found three coins in Paris."
            for answerable in (True, False):
                for question_index in range(3):
                    source[split].append({
                        "id": f"{split}-{index}-{answerable}-{question_index}",
                        "title": title, "context": context,
                        "question": f"{'Supported' if answerable else 'Unsupported'} question {question_index}?",
                        "answers": {"text": ["Alice"], "answer_start": [context.index("Alice")]}
                        if answerable else {"text": [], "answer_start": []},
                    })
    return source


MANIFEST = {"dataset_id": "rajpurkar/squad_v2", "revision": "fixture"}


class BuilderTest(unittest.TestCase):
    def test_balanced_ratio_labels_positions_and_source_fidelity(self):
        source = fixture()
        records, metadata = build(source, MANIFEST)
        self.assertEqual([len(records[s]) for s in ("train", "val", "test")], [64, 8, 8])
        self.assertEqual(metadata["evaluation_examples_per_category"], 2)
        for split, examples in records.items():
            self.assertEqual(len(set(metadata["splits"][split]["categories"].values())), 1)
            for row in examples:
                self.assertEqual(len(row["subquestions"]), 3)
                self.assertEqual(sum(row["answerability_mask"]), row["num_answerable"])
                self.assertFalse(row["refined"])
                self.assertEqual(row["source_split"], "train" if split == "train" else "validation")
        title_sets = [{row["title"] for row in records[s]} for s in ("train", "val", "test")]
        self.assertTrue(title_sets[0].isdisjoint(title_sets[1]))
        self.assertTrue(title_sets[1].isdisjoint(title_sets[2]))

    def test_deterministic_even_if_source_order_changes(self):
        source = fixture()
        first = build(source, MANIFEST)
        reordered = {split: list(reversed(rows)) for split, rows in source.items()}
        self.assertEqual(first, build(reordered, MANIFEST))
        self.assertNotEqual(first[0], build(source, MANIFEST, seed=17)[0])

    def test_rejects_overlapping_source_articles(self):
        source = fixture()
        source["validation"][0]["title"] = source["train"][0]["title"]
        with self.assertRaises(ValueError):
            build(source, MANIFEST)

    def test_normalized_duplicate_questions_never_form_a_triple(self):
        source = fixture()
        duplicate = copy.deepcopy(source["train"][0])
        duplicate["id"] = "duplicate-id"
        duplicate["question"] = "  SUPPORTED   QUESTION 0?  "
        source["train"].append(duplicate)
        _, _, excluded = make_candidates(source, seed=42)
        self.assertEqual(excluded["duplicate_questions"], 1)
        build(source, MANIFEST)

    def test_validator_rejects_altered_gold_answers(self):
        source = fixture()
        records, metadata = build(source, MANIFEST)
        _, lookup, _ = make_candidates(source, seed=42)
        records = copy.deepcopy(records)
        part = next(part for row in records["train"] for part in row["subquestions"] if part["answerable"])
        part["answers"]["text"][0] = "Bob"
        with self.assertRaisesRegex(ValueError, "altered"):
            validate(records, lookup, metadata["evaluation_examples_per_category"])

    def test_conflicting_duplicate_labels_are_both_excluded(self):
        source = fixture()
        duplicate = copy.deepcopy(source["train"][0])
        duplicate["id"] = "conflicting-id"
        duplicate["answers"] = {"text": [], "answer_start": []}
        source["train"].append(duplicate)
        candidates, _, excluded = make_candidates(source, seed=42)
        self.assertEqual(excluded["conflicting_duplicate_questions"], 2)
        excluded_ids = {duplicate["id"], source["train"][0]["id"]}
        self.assertTrue(all(part["id"] not in excluded_ids
                            for candidate in candidates for part in candidate["parts"]))

    def test_insufficient_categories_fail_explicitly(self):
        source = fixture()
        source = {split: [row for row in rows if row["answers"]["text"]]
                  for split, rows in source.items()}
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            build(source, MANIFEST)


if __name__ == "__main__":
    unittest.main()
