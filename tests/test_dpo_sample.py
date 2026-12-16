from collections import Counter
import json
import unittest

from inference.common import load_prompt, render_messages
from training.dpo_sample import ROOT, match_sft_references, select_pilot, shard, trim_at_eos

CATEGORIES = ["0_answerable_3_unanswerable", "1_answerable_2_unanswerable",
              "2_answerable_1_unanswerable", "3_answerable_0_unanswerable"]


def rows(per_category=50):
    return [{"id": f"ex-{c}-{i}", "category": c} for i in range(per_category) for c in CATEGORIES]


class DpoSampleTests(unittest.TestCase):
    def test_pilot_takes_weighted_counts_stably_in_dataset_order(self):
        data = rows()
        counts = {"_note": "ignored", **{c: n for c, n in zip(CATEGORIES, [4, 14, 14, 14])}}
        pilot = select_pilot(data, counts)
        self.assertEqual(Counter(r["category"] for r in pilot), dict(zip(CATEGORIES, [4, 14, 14, 14])))
        self.assertEqual(pilot, select_pilot(list(reversed(data)), counts)[::-1])
        positions = [data.index(r) for r in pilot]
        self.assertEqual(positions, sorted(positions))
        # A smaller pilot is a subset of a larger one with the same ranking.
        smaller = select_pilot(data, dict(zip(CATEGORIES, [2, 7, 7, 7])))
        self.assertTrue({r["id"] for r in smaller} <= {r["id"] for r in pilot})

    def test_pilot_rejects_missing_or_oversized_counts(self):
        with self.assertRaises(ValueError):
            select_pilot(rows(), dict(zip(CATEGORIES[:3], [1, 1, 1])))
        with self.assertRaises(ValueError):
            select_pilot(rows(5), dict(zip(CATEGORIES, [6, 1, 1, 1])))

    def test_config_pilots_fit_the_pinned_splits(self):
        config = json.loads((ROOT / "configs/dpo_sample_qwen3_8b.json").read_text())
        pilots = {s: c for s, c in config["pilot"].items() if not s.startswith("_")}
        totals = {s: sum(v for k, v in c.items() if not k.startswith("_")) for s, c in pilots.items()}
        self.assertEqual(totals, {"train": 500, "val": 250})
        self.assertEqual(set(pilots), set(config["data"]["splits"]))

    def test_sft_references_match_by_prompt_text_not_position(self):
        prompt = load_prompt(ROOT / "prompts/evaluation/naive_prompt.txt")
        data = [{"id": f"r{i}", "context": f"C{i}", "question": f"Q{i}"} for i in range(3)]
        sft = [{"x": render_messages(prompt, r)[0]["content"], "y": f"y-{r['id']}"} for r in data][::-1]
        self.assertEqual(match_sft_references(data, prompt, sft), {"r0": "y-r0", "r1": "y-r1", "r2": "y-r2"})
        sft[0]["x"] += " "
        with self.assertRaisesRegex(ValueError, "matches no SFT input"):
            match_sft_references(data, prompt, sft)

    def test_shards_partition_rows(self):
        data = rows(7)
        parts = [shard(data, 3, i) for i in range(3)]
        self.assertEqual(sorted(r["id"] for p in parts for r in p), sorted(r["id"] for r in data))
        with self.assertRaises(ValueError):
            shard(data, 3, 3)

    def test_trim_at_eos_drops_padding(self):
        self.assertEqual(trim_at_eos([5, 6, 151645, 151643, 151643], [151645, 151643]), ([5, 6, 151645], True))
        self.assertEqual(trim_at_eos([5, 6, 7], [151645]), ([5, 6, 7], False))

    def test_config_matches_sft_training_setup(self):
        config = json.loads((ROOT / "configs/dpo_sample_qwen3_8b.json").read_text())
        sft = json.loads((ROOT / "configs/sft_lora_qwen3_8b.json").read_text())
        for key in ("model_id", "revision", "chat_template_kwargs", "attn_implementation"):
            self.assertEqual(config["model"][key], sft["model"][key], key)
        prompt = load_prompt(ROOT / config["prompt"])
        messages = render_messages(prompt, {"id": "x", "context": "C", "question": "Q"})
        self.assertEqual([m["role"] for m in messages], ["user"])


if __name__ == "__main__":
    unittest.main()
