import unittest

import contextlib
import io
import json
from pathlib import Path
import tempfile

from training.dpo_pairs import classify, mix, parse_ratio, read_jsonl, sample_index, select_mix


def gold(mask):
    return {"subquestions": [{"answerable": a} for a in mask]}


class DpoPairsTests(unittest.TestCase):
    def test_sample_index_from_setup(self):
        self.assertEqual(sample_index("qwen3-8b-sft__dpo-t1p095-k7__naive"), 7)
        with self.assertRaises(ValueError):
            sample_index("qwen3-8b__recommended__naive")

    def test_chosen_requires_strict_success_on_every_part(self):
        self.assertEqual(classify(gold([True, False]), ["correct", "abstention"]), "chosen")
        # A supported premise correction is lenient success only, so never chosen or rejected.
        self.assertIsNone(classify(gold([True, False]), ["correct", "correction_supported"]))

    def test_rejected_must_fail_in_exactly_one_kind(self):
        self.assertEqual(classify(gold([True, True, False]), ["over_abstention", "correct", "abstention"]),
                         "over_abstention")
        self.assertEqual(classify(gold([True, True, False]), ["over_abstention", "over_abstention", "abstention"]),
                         "over_abstention")
        self.assertEqual(classify(gold([False, False]), ["fabrication", "abstention"]), "fabrication")
        self.assertIsNone(classify(gold([True, False]), ["over_abstention", "fabrication"]))
        # A false correction of an answerable part is over-abstention, as in the team scorer.
        self.assertEqual(classify(gold([True, True, False]), ["false_correction", "correct", "abstention"]),
                         "over_abstention")
        self.assertEqual(classify(gold([True, True, False]), ["false_correction", "over_abstention", "abstention"]),
                         "over_abstention")
        self.assertIsNone(classify(gold([True, False]), ["false_correction", "fabrication"]))
        self.assertIsNone(classify(gold([True, False]), ["wrong", "abstention"]))
        self.assertIsNone(classify(gold([True, False]), ["correct", "other_unanswerable"]))

    def test_mix_follows_ratio_and_spreads_over_questions(self):
        def pair(i, kind, rank):
            return {"id": f"q{i}", "pair_type": kind, "rank_in_question": rank}
        pairs = ([pair(i, "over_abstention", r) for i in range(10) for r in range(2)]
                 + [pair(i, "fabrication", 0) for i in range(4)])
        kept = select_mix(pairs, parse_ratio("2:1"))
        kinds = [p["pair_type"] for p in kept]
        self.assertEqual((kinds.count("over_abstention"), kinds.count("fabrication")), (8, 4))
        self.assertTrue(all(p["rank_in_question"] == 0 for p in kept))  # first pairs before second pairs
        kept = select_mix(pairs, (2, 1), target=9)
        kinds = [p["pair_type"] for p in kept]
        self.assertEqual((kinds.count("over_abstention"), kinds.count("fabrication")), (6, 3))
        with self.assertRaises(ValueError):
            parse_ratio("2:0")

    def test_mix_combines_rounds_and_refuses_a_question_in_two_rounds(self):
        tmp = Path(tempfile.mkdtemp())
        def write(name, rows):
            (tmp / name).write_text("".join(json.dumps({"id": q, "pair_type": k, "rank_in_question": r,
                                                         "category": "c", "chosen_token_ids": [1, 2],
                                                         "rejected_token_ids": [3]}) + "\n" for q, k, r in rows))
            return tmp / name
        a = write("a.jsonl", [(f"a{i}", "over_abstention", 0) for i in range(5)] + [("a0", "fabrication", 0)])
        b = write("b.jsonl", [(f"b{i}", "over_abstention", 0) for i in range(3)] + [("b0", "fabrication", 0),
                                                                                     ("b1", "fabrication", 0)])
        with contextlib.redirect_stdout(io.StringIO()):
            summary = mix([a, b], tmp / "out.jsonl", (2, 1), target=9)
        self.assertEqual(summary["by_type"], {"over_abstention": 6, "fabrication": 3})
        self.assertEqual(summary["candidates_by_type"], {"over_abstention": 8, "fabrication": 3})
        self.assertEqual(len(read_jsonl(tmp / "out.jsonl")), 9)
        c = write("c.jsonl", [("a1", "fabrication", 0)])
        with self.assertRaisesRegex(SystemExit, "a1"):
            mix([a, c], tmp / "out2.jsonl", (2, 1))


if __name__ == "__main__":
    unittest.main()
