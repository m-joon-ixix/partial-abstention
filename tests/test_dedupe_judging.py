"""dedupe_judging stage -> judge -> collect -> expand must equal judging every response directly."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from evaluation import dedupe_judging as dd
from evaluation.collect_judgments_v3 import collect
from evaluation.prepare_closed_judge_batches import prepare
from evaluation.score_v3 import score

SETUPS = ["m-sft__p__naive", "m-sft-dpo-a__p__naive", "m-sft-dpo-b__p__naive"]
CATEGORIES = ["3_answerable_0_unanswerable", "2_answerable_1_unanswerable",
              "1_answerable_2_unanswerable", "0_answerable_3_unanswerable"]


def gold_row(i):
    category = CATEGORIES[i % 4]
    answerable = int(category[0])
    return {"id": f"q{i}", "category": category, "context": f"Passage {i} about things.",
            "question": f"Three things about {i}?",
            "subquestions": [{"question": f"part {j} of {i}?", "answerable": j < answerable,
                              "answers": {"text": [f"ans{j}"] if j < answerable else []}} for j in range(3)]}


def fake_verdict(case):
    """Deterministic in the request Terra sees, as the dedupe relies on."""
    parts = []
    for j, sub in enumerate(case["subquestions"]):
        if (len(case["response"]) + j) % 3 == 0:
            parts.append({"index": j, "decision": "abstention", "evidence": "", "context_evidence": "",
                          "correct": None, "note": "declined"})
        else:
            parts.append({"index": j, "decision": "answered", "evidence": "", "context_evidence": "",
                          "correct": sub["reference_answerable"] and len(case["response"]) % 2 == 0, "note": "n"})
    return {"parts": parts}


def judge_all(input_dir, skip=()):
    """Writes results/ exactly as judge_v3_closed does, with fake verdicts."""
    manifest = json.loads((input_dir / "manifest.json").read_text())
    for batch in manifest["batches"]:
        cases = [json.loads(l) for l in (input_dir / "batches" / batch["name"]).read_text().splitlines()]
        folder = input_dir.parent / "results" / batch["name"].removesuffix(".jsonl")
        folder.mkdir(parents=True)
        rows = [{k: c[k] for k in ("setup", "run_id", "id", "response_sha256")} | {"judgment": fake_verdict(c)}
                for c in cases if (c["setup"], c["id"]) not in skip]
        (folder / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (folder / "profile.json").write_text(json.dumps({"batch_sha256": batch["sha256"], "model": "terra",
                                                         "reasoning_effort": "medium", "rubric_sha256": "r",
                                                         "worker": "w"}))
        (folder / "complete.json").write_text("{}")


class DedupeJudgingTests(unittest.TestCase):
    def setUp(self):
        self.bundle = Path(tempfile.mkdtemp())
        gold = [gold_row(i) for i in range(12)]
        (self.bundle / "input.jsonl").write_text("".join(json.dumps(g) + "\n" for g in gold))
        # b repeats sft on even questions, a on questions divisible by 3; everything else is new.
        for s, setup in enumerate(SETUPS):
            rows = []
            for i, g in enumerate(gold):
                same = s == 0 or (s == 1 and i % 3 == 0) or (s == 2 and i % 2 == 0)
                text = f"Answer to {i}." if same else f"Answer to {i} from {setup}, version {s}{'!' * i}"
                rows.append({"id": g["id"], "run_id": f"run-{s}", "input": g, "response": text})
            path = self.bundle / "outputs" / setup / "seed-0.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def test_stage_keeps_each_distinct_answer_once(self):
        m = dd.stage(self.bundle, setups=SETUPS, questions_per_batch=5)
        self.assertEqual((m["responses"], m["distinct"]), (36, 12 + 8 + 6))
        self.assertEqual(m["judged_per_setup"], {SETUPS[0]: 12, SETUPS[1]: 8, SETUPS[2]: 6})
        staged = [json.loads(l) for p in sorted((self.bundle / dd.STAGE / "input" / "batches").iterdir())
                  for l in p.read_text().splitlines()]
        keys = [(c["id"], c["response_sha256"]) for c in staged]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(m["entries"][SETUPS[2]]["q0"]["judged_as"], SETUPS[0])
        with self.assertRaises(SystemExit):
            dd.stage(self.bundle, setups=SETUPS)

    def test_expand_equals_judging_every_response(self):
        dd.stage(self.bundle, setups=SETUPS, questions_per_batch=5)
        judge_all(self.bundle / dd.STAGE / "input")
        collect(self.bundle / dd.STAGE / "input", self.bundle / dd.STAGE / "results", self.bundle / dd.STAGE / "judgments-v3")
        summary = dd.expand(self.bundle)
        self.assertEqual(summary["setups"][SETUPS[2]]["reused"], 6)

        direct = Path(tempfile.mkdtemp())
        prepare(self.bundle, direct / "input", questions_per_batch=5)
        judge_all(direct / "input")
        collect(direct / "input", direct / "results", direct / "judgments-v3")

        expanded = self.bundle / "judge-v3" / "judgments-v3"
        for setup in SETUPS:
            got = [json.loads(l) for l in (expanded / f"{setup}.jsonl").read_text().splitlines()]
            want = [json.loads(l) for l in (direct / "judgments-v3" / f"{setup}.jsonl").read_text().splitlines()]
            self.assertEqual([{k: v for k, v in r.items() if k != "judged_as"} for r in got], want)

        # Scores, CIs, comparisons and summary.md come out byte-identical.
        with mock.patch("builtins.print"):
            score(sorted(expanded.glob("*.jsonl")), self.bundle / "input.jsonl", direct / "s1", boot=50)
            score(sorted((direct / "judgments-v3").glob("*.jsonl")), self.bundle / "input.jsonl", direct / "s2", boot=50)
        files = sorted(p.name for p in (direct / "s1").iterdir())
        self.assertEqual(files, sorted(p.name for p in (direct / "s2").iterdir()))
        for name in files:
            self.assertEqual((direct / "s1" / name).read_bytes(), (direct / "s2" / name).read_bytes(), name)

    def test_reuse_takes_earlier_verdicts_and_matches_direct_judging(self):
        # An earlier bundle judged SFT alone (same setup name as in the new bundle).
        old = Path(tempfile.mkdtemp())
        (old / "input.jsonl").write_bytes((self.bundle / "input.jsonl").read_bytes())
        (old / "outputs" / SETUPS[0]).mkdir(parents=True)
        (old / "outputs" / SETUPS[0] / "seed-0.jsonl").write_bytes(
            (self.bundle / "outputs" / SETUPS[0] / "seed-0.jsonl").read_bytes())
        prepare(old, old / "input", questions_per_batch=5)
        judge_all(old / "input")
        collect(old / "input", old / "results", old / "judgments-v3")

        m = dd.stage(self.bundle, setups=SETUPS, questions_per_batch=5, reuse=[old / "judgments-v3"])
        # SFT (12) and everything repeating it (4 + 6) come from the earlier verdicts; 8 + 6 new are judged.
        self.assertEqual(m["judged_per_setup"], {SETUPS[0]: 0, SETUPS[1]: 8, SETUPS[2]: 6})
        self.assertEqual((m["reused_from_earlier"], m["staged_responses"]), (12 + 4 + 6, 14))
        judge_all(self.bundle / dd.STAGE / "input")
        collect(self.bundle / dd.STAGE / "input", self.bundle / dd.STAGE / "results",
                self.bundle / dd.STAGE / "judgments-v3")
        summary = dd.expand(self.bundle)
        self.assertEqual(summary["setups"][SETUPS[0]]["from_earlier"], 12)

        direct = Path(tempfile.mkdtemp())
        prepare(self.bundle, direct / "input", questions_per_batch=5)
        judge_all(direct / "input")
        collect(direct / "input", direct / "results", direct / "judgments-v3")
        for setup in SETUPS:
            got = [json.loads(l) for l in (self.bundle / "judge-v3" / "judgments-v3" / f"{setup}.jsonl").read_text().splitlines()]
            want = [json.loads(l) for l in (direct / "judgments-v3" / f"{setup}.jsonl").read_text().splitlines()]
            self.assertEqual([{k: v for k, v in r.items() if k != "judged_as"} for r in got], want)

    def test_expand_refuses_when_an_owner_verdict_is_missing(self):
        dd.stage(self.bundle, setups=SETUPS, questions_per_batch=5)
        judge_all(self.bundle / dd.STAGE / "input", skip={(SETUPS[0], "q0")})
        collect(self.bundle / dd.STAGE / "input", self.bundle / dd.STAGE / "results",
                self.bundle / dd.STAGE / "judgments-v3")
        with self.assertRaisesRegex(SystemExit, "3 responses have no verdict"):
            dd.expand(self.bundle)
        self.assertFalse((self.bundle / "judge-v3" / "judgments-v3" / f"{SETUPS[0]}.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
