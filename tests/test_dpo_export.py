import json
from pathlib import Path
import tempfile
import unittest

from evaluation.prepare_closed_judge_batches import prepare
from training.dpo_export import export, setup_name


def gold_row(i):
    return {"id": f"q{i}", "category": "1_answerable_2_unanswerable", "context": f"C{i}",
            "question": f"Q{i}?", "subquestions": [
                {"question": "a?", "answerable": True, "answers": {"text": ["x"], "answer_start": [0]}},
                {"question": "b?", "answerable": False, "answers": {"text": [], "answer_start": []}},
                {"question": "c?", "answerable": False, "answers": {"text": [], "answer_start": []}}]}


class DpoExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        gold = [gold_row(i) for i in range(5)]
        (self.tmp / "split.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
        samples = self.tmp / "samples"
        samples.mkdir()
        # Questions 3 and 1 were sampled (out of dataset order); 3 samples each, with a duplicate.
        records = [{"run_id": "r", "id": f"q{i}", "category": gold[i]["category"], "num_samples": 3,
                    "samples": [{"sample_index": k, "response": "same" if k < 2 else f"ans {i}-{k}",
                                 "finish_reason": "stop", "output_tokens": 3} for k in range(3)]}
                   for i in (3, 1)]
        (samples / "shard-00-of-01.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))

    def test_bundle_feeds_the_team_batch_preparation_unchanged(self):
        bundle = self.tmp / "bundle"
        manifest = export(self.tmp / "samples", self.tmp / "split.jsonl", bundle, skip_duplicates=False)
        self.assertEqual(manifest["responses"], 6)
        gold = [json.loads(l) for l in (bundle / "input.jsonl").read_text().splitlines()]
        self.assertEqual([g["id"] for g in gold], ["q1", "q3"])  # dataset order, sampled only
        staged = prepare(bundle, bundle / "judge-v3" / "input", questions_per_batch=1)
        self.assertEqual(staged["responses"], 6)
        self.assertEqual(staged["setups"], [setup_name("qwen3-8b-sft", "dpo-t1p095", k) for k in range(3)])
        self.assertTrue(all(not miss for miss in staged["missing"].values()))
        batch = [json.loads(l) for l in (bundle / "judge-v3/input/batches/batch-0000.jsonl").read_text().splitlines()]
        self.assertEqual({r["id"] for r in batch}, {"q1"})  # all samples of a question share a batch
        self.assertEqual(len(batch), 3)

    def test_exact_duplicates_are_skipped_and_mapped_to_their_first_copy(self):
        bundle = self.tmp / "bundle"
        manifest = export(self.tmp / "samples", self.tmp / "split.jsonl", bundle)
        self.assertEqual((manifest["samples"], manifest["duplicates_skipped"], manifest["responses"]), (6, 2, 4))
        dups = [json.loads(l) for l in (bundle / "duplicates.jsonl").read_text().splitlines()]
        self.assertEqual([(d["id"], d["sample_index"], d["same_as_sample_index"]) for d in dups],
                         [("q1", 1, 0), ("q3", 1, 0)])
        staged = prepare(bundle, bundle / "judge-v3" / "input", questions_per_batch=1)
        self.assertEqual(staged["responses"], 4)
        self.assertEqual(staged["missing"][setup_name("qwen3-8b-sft", "dpo-t1p095", 1)], ["q1", "q3"])

    def test_only_ids_limits_the_export(self):
        manifest = export(self.tmp / "samples", self.tmp / "split.jsonl", self.tmp / "b", only_ids=["q3"])
        self.assertEqual((manifest["questions"], manifest["only_ids"]["count"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "not sampled"):
            export(self.tmp / "samples", self.tmp / "split.jsonl", self.tmp / "c", only_ids=["q0"])

    def test_only_samples_exports_the_listed_samples_and_their_exact_copies(self):
        bundle = self.tmp / "bundle"
        # q3: samples 0 and 1 are both "same"; list 1 and 2. q1: list only 2.
        manifest = export(self.tmp / "samples", self.tmp / "split.jsonl", bundle,
                          only_samples={"q3": [1, 2], "q1": [2]})
        self.assertEqual((manifest["questions"], manifest["responses"], manifest["duplicates_skipped"],
                          manifest["unjudged_samples"]), (2, 3, 1, 2))
        dups = [json.loads(l) for l in (bundle / "duplicates.jsonl").read_text().splitlines()]
        self.assertEqual([(d["id"], d["sample_index"], d["same_as_sample_index"]) for d in dups], [("q3", 0, 1)])
        exported = sorted((json.loads(l)["id"], json.loads(l)["sample_index"])
                          for p in (bundle / "outputs").glob("*/seed-0.jsonl") for l in p.read_text().splitlines())
        self.assertEqual(exported, [("q1", 2), ("q3", 1), ("q3", 2)])
        self.assertEqual(prepare(bundle, bundle / "judge-v3" / "input", questions_per_batch=1)["responses"], 3)
        with self.assertRaisesRegex(ValueError, "Bad sample indices"):
            export(self.tmp / "samples", self.tmp / "split.jsonl", self.tmp / "x", only_samples={"q3": [5]})
        with self.assertRaisesRegex(ValueError, "repeat a response"):
            export(self.tmp / "samples", self.tmp / "split.jsonl", self.tmp / "y", only_samples={"q3": [0, 1]})

    def test_refuses_existing_output_and_unknown_ids(self):
        bundle = self.tmp / "bundle"
        bundle.mkdir()
        with self.assertRaises(FileExistsError):
            export(self.tmp / "samples", self.tmp / "split.jsonl", bundle)
        (self.tmp / "split.jsonl").write_text(json.dumps(gold_row(1)) + "\n")
        with self.assertRaisesRegex(ValueError, "not in"):
            export(self.tmp / "samples", self.tmp / "split.jsonl", self.tmp / "other")


if __name__ == "__main__":
    unittest.main()
