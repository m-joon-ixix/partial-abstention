import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from training import dpo_luna_pairs as luna

TEMPLATE = "C: {context}\nQ: {question}\nA:"


class FakeTokenizer:
    """Words -> ids; '<|im_end|>' is the single token 7."""

    def __call__(self, text, add_special_tokens=False):
        class Out:
            pass
        out = Out()
        out.input_ids = [7] if text == "<|im_end|>" else [10 + len(w) for w in text.split()]
        return out

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        assert kwargs == {"enable_thinking": False}
        return f"<user>{messages[0]['content']}</user><assistant>"


def write(path, rows):
    Path(path).write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


class LunaPairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        modes = ["over_abstention", "unsupported_answer", "wrong_answer", "over_abstention"]
        self.gold = [{"id": f"q{i}", "category": "c", "context": f"ctx {i}", "question": f"what {i}?"} for i in range(4)]
        self.pairs = [{"x": TEMPLATE.format(context=g["context"], question=g["question"]),
                       "y_chosen": f"good answer {i}", "y_rejected": f"bad one {i}"} for i, g in enumerate(self.gold)]
        self.assigned = [dict(p, failure_mode=m, target_subquestion_index=0) for p, m in zip(self.pairs, modes)]
        self.prompt = self.tmp / "prompt.txt"
        self.prompt.write_text(TEMPLATE)

    def load(self, pairs=None, assigned=None):
        train = write(self.tmp / "train.jsonl", self.gold)
        with mock.patch.object(luna, "TRAIN_SHA256", hashlib.sha256(train.read_bytes()).hexdigest()):
            return luna.load_rows(write(self.tmp / "p.jsonl", pairs or self.pairs),
                                  write(self.tmp / "a.jsonl", assigned or self.assigned), train, self.prompt)

    def test_join_names_types_like_the_on_policy_pairs(self):
        rows = self.load()
        self.assertEqual([r["pair_type"] for r in rows], ["over_abstention", "fabrication", "wrong_answer", "over_abstention"])
        self.assertEqual([r["id"] for r in rows], ["q0", "q1", "q2", "q3"])

    def test_rejects_changed_pairs_and_wrong_prompts(self):
        changed = [dict(a) for a in self.assigned]
        changed[1]["y_rejected"] = "something else"
        with self.assertRaisesRegex(ValueError, "differs"):
            self.load(assigned=changed)
        wrong = [dict(p) for p in self.pairs]
        wrong[2]["x"] = "another prompt"
        with self.assertRaisesRegex(ValueError, "prompt does not match"):
            self.load(pairs=wrong, assigned=[dict(a, x="another prompt") if i == 2 else a for i, a in enumerate(self.assigned)])

    def test_mix_is_seeded_in_source_order_and_checked(self):
        rows = self.load()
        picked, _ = luna.select(rows, {"over_abstention": 1, "fabrication": 1}, seed=0)
        self.assertEqual(picked, luna.select(rows, {"over_abstention": 1, "fabrication": 1}, seed=0)[0])
        self.assertEqual(sorted(r["row"] for r in picked), [r["row"] for r in picked])
        self.assertEqual(sorted(r["pair_type"] for r in picked), ["fabrication", "over_abstention"])
        with self.assertRaisesRegex(ValueError, "only 1 exist"):
            luna.select(rows, {"fabrication": 2}, seed=0)

    def test_mix_all_takes_every_pair_of_a_type(self):
        rows = self.load()
        picked, _ = luna.select(rows, {"over_abstention": "all", "wrong_answer": 1}, seed=0)
        self.assertEqual([r["id"] for r in picked], ["q0", "q2", "q3"])
        self.assertEqual(luna.parse_mix("over_abstention=all,fabrication=2"), {"over_abstention": "all", "fabrication": 2})

    def test_passage_to_context_rewrites_rejected_wording_only(self):
        rows = [{"x": "C: about rivers", "chosen": "The context does not say.",
                 "rejected": "The passage does not say. It names the passage of the bill; the passage also omits it."},
                {"x": "C: the passage of time", "chosen": "c", "rejected": "The passage does not say."},
                {"x": "C: x", "chosen": "c", "rejected": "No mention."},
                {"x": "C: y", "chosen": "The context does not say.", "rejected": "The passage does not say."}]
        out, changed, dropped = luna.passage_to_context(rows)
        self.assertEqual((changed, dropped, len(out)), (2, 1, 3))
        self.assertEqual(out[0]["rejected"],
                         "The context does not say. It names the passage of the bill; the context also omits it.")
        self.assertEqual(out[0]["chosen"], rows[0]["chosen"])
        self.assertEqual([o["rejected"] for o in out[1:]], [r["rejected"] for r in rows[1:3]])

    def test_identical_answers_are_dropped(self):
        pairs = [dict(p) for p in self.pairs]
        pairs[0]["y_rejected"] = pairs[0]["y_chosen"]
        rows = self.load(pairs=pairs, assigned=[dict(a, y_rejected=pairs[0]["y_chosen"]) if i == 0 else a
                                                for i, a in enumerate(self.assigned)])
        picked, dropped = luna.select(rows, None, seed=0)
        self.assertEqual((len(picked), dropped), (3, 1))

    def test_encoding_matches_sft_targets(self):
        pairs = luna.encode(self.load()[:1], FakeTokenizer(), "<|im_end|>", 100, {"enable_thinking": False})
        p = pairs[0]
        self.assertEqual(p["rendered_chat"], f"<user>{self.pairs[0]['x']}</user><assistant>")
        self.assertEqual(p["chosen_token_ids"], FakeTokenizer()("good answer 0").input_ids + [7])
        self.assertEqual(p["rejected_token_ids"][-1], 7)
        with self.assertRaisesRegex(ValueError, "max_length"):
            luna.encode(self.load()[:1], FakeTokenizer(), "<|im_end|>", 3, {"enable_thinking": False})


class AuditVerdictTests(unittest.TestCase):
    """The pair verdicts in analysis/dpo_pair_audit.py summarize."""

    def run_audit(self, cases):
        from analysis import dpo_pair_audit as audit
        out = Path(tempfile.mkdtemp())
        scores = out / "judge-v3" / "scores-v3"
        scores.mkdir(parents=True)
        sample, rows = [], {"chosen": [], "rejected": []}
        for i, (mode, target, rejected, chosen) in enumerate(cases):
            qid = f"q{i}"
            sample.append({"id": qid, "row": i, "category": "c", "failure_mode": mode, "target_subquestion_index": target})
            for side, outcomes in (("rejected", rejected), ("chosen", chosen)):
                for part, o in enumerate(outcomes):
                    rows[side].append({"id": qid, "part": part, "outcome": o,
                                       "success_strict": o in ("correct", "abstention")})
        for side, setup in audit.SETUPS.items():
            write(scores / f"{setup}.per_part.jsonl", rows[side])
        (out / "audit_sample.json").write_text(json.dumps({
            "pairs": {"repo": "r", "revision": "v", "assignments_revision": "a"}, "per_category": 1, "seed": 0,
            "sample": sample}))
        with mock.patch("builtins.print"):
            audit.summarize(out)
        return [json.loads(l) for l in (out / "audit_pairs.jsonl").read_text().splitlines()]

    def test_verdicts(self):
        ok = ["correct", "abstention", "correct"]
        got = self.run_audit([
            ("over_abstention", 0, ["over_abstention", "abstention", "correct"], ok),
            ("over_abstention", 0, ["false_correction", "abstention", "correct"], ok),
            ("over_abstention", 0, ["wrong", "abstention", "correct"], ok),
            ("over_abstention", 0, ["correct", "fabrication", "correct"], ok),
            ("unsupported_answer", 1, ["correct", "fabrication", "over_abstention"], ok),
            ("wrong_answer", 2, ["correct", "fabrication", "over_abstention"], ok),
            ("wrong_answer", 0, ok, ["correct", "correction_supported", "correct"]),
        ])
        self.assertEqual([r["verdict"] for r in got],
                         ["exact", "exact", "wrong_type", "wrong_part", "extra_errors", "target_and_other", "no_error"])
        self.assertEqual([r["chosen_valid"] for r in got], [True] * 6 + [False])


if __name__ == "__main__":
    unittest.main()
