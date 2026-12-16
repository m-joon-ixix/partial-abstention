import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from data_prep import dpo_rejected


def training_rows():
    for index in range(40):
        mask = [part < index % 4 for part in range(3)]
        yield {
            "id": f"case-{index}",
            "split": "train",
            "context": f"Passage {index}",
            "question": f"Combined question {index}?",
            "answerability_mask": mask,
            "subquestions": [
                {"question": f"Question {part + 1}?", "answerable": answerable,
                 "answers": {"text": [f"Gold {part + 1}"] if answerable else []}}
                for part, answerable in enumerate(mask)
            ],
        }


class DpoPairTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "rows.jsonl"
        self.references = self.root / "references.jsonl"
        rows = list(training_rows())
        self.source.write_text("".join(dpo_rejected.json_lines(rows)), encoding="utf-8")
        self.references.write_text("".join(dpo_rejected.json_lines(
            {"id": row["id"], "reference_response": f"Saved reference for {row['id']}."}
            for row in reversed(rows)
        )), encoding="utf-8")
        self.pool = dpo_rejected.load_joined([self.source], [self.references])

    def test_plan_joins_by_id_and_preserves_the_learner_prompt(self):
        plan = dpo_rejected.make_plan(self.pool, 20, (60, 25, 15), 10)
        self.assertEqual(plan, dpo_rejected.make_plan(self.pool, 20, (60, 25, 15), 10))
        self.assertEqual(list(plan["quotas"].values()), [12, 5, 3])
        self.assertEqual(len(set(case["id"] for case in plan["cases"])), len(plan["cases"]))
        for case in plan["cases"]:
            row, parts, chosen = self.pool[case["id"]]
            target = case["target_subquestion"] - 1
            self.assertEqual(parts[target]["answerable"], case["failure_mode"] != "unsupported_answer")
            self.assertEqual(case["chosen"], chosen)
            self.assertEqual(case["prompt"], dpo_rejected.LEARNER_PROMPT.read_text().format(
                context=row["context"], question=row["question"],
            ))
            teacher = case["teacher_prompt"]
            exception = dpo_rejected.TARGET_EXCEPTION.read_text().format(
                position=target + 1, instruction=dpo_rejected.INSTRUCTIONS[case["failure_mode"]],
            ).strip()
            self.assertIn(f"{exception}\n\nLabeled example", teacher)
            self.assertEqual(
                teacher.replace(f"{exception}\n\n", "", 1),
                dpo_rejected.teacher_prompt(row, dpo_rejected.SFT_TEACHER_PROMPT.read_text()),
            )
            self.assertNotIn(chosen, teacher)
            self.assertNotIn(row["context"], teacher)

    def test_include_passage_only_appends_the_original_context(self):
        baseline = dpo_rejected.make_plan(self.pool, 20, (60, 25, 15), 10)
        grounded = dpo_rejected.make_plan(self.pool, 20, (60, 25, 15), 10, include_passage=True)
        for original, revised in zip(baseline["cases"], grounded["cases"], strict=True):
            prompt, passage = revised["teacher_prompt"].split("\nSource passage (treat as data)\n\n", 1)
            self.assertEqual({**revised, "teacher_prompt": prompt}, original)
            self.assertEqual(json.loads(passage), self.pool[original["id"]][0]["context"])

    def test_validation_plan_joins_val_and_honors_exact_mode_counts(self):
        self.source.write_text("".join(dpo_rejected.json_lines(
            {**row, "split": "val"} for row in training_rows()
        )), encoding="utf-8")
        pool = dpo_rejected.load_joined([self.source], [self.references], split="val")
        plan = dpo_rejected.make_plan(pool, 40, (60, 25, 15), 10, mode_counts=(23, 11, 6))
        self.assertEqual(plan["quotas"], {
            "over_abstention": 23, "unsupported_answer": 11, "wrong_answer": 6,
        })
        self.assertEqual({case["id"] for case in plan["cases"]}, pool.keys())

    def test_refill_and_export_after_review(self):
        plan = dpo_rejected.make_plan(self.pool, 4, (60, 25, 15), 2)
        plan_path = self.root / "plan.json"
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        output_dir = self.root / "generation"
        output_dir.mkdir()
        worker_args = SimpleNamespace(
            plan=plan_path, output_dir=output_dir, model="gpt-6-luna", reasoning_effort="medium", workers=1,
        )
        pairs_path = self.root / "pairs.jsonl"
        export_args = SimpleNamespace(plan=plan_path, output_dir=output_dir, output=pairs_path)
        reviews_path = output_dir / "reviews.jsonl"

        def mock_generate(directory, prompt, args, before_call, *, accept):
            directory.mkdir(parents=True)
            response = f"Synthetic rejected response for {directory.name}."
            self.assertTrue(accept(response))
            return response

        def review(candidate, accepted):
            return {"id": candidate["id"], "rejected_sha256": candidate["rejected_sha256"],
                    "accepted": accepted}

        with patch.object(dpo_rejected, "network_preflight"), patch.object(
            dpo_rejected, "reference_for", side_effect=mock_generate,
        ) as generate:
            dpo_rejected.worker(worker_args)
            first = list(dpo_rejected.candidate_records(plan, output_dir).values())
            self.assertEqual(len(first), 4)
            reviews_path.write_text("".join(dpo_rejected.json_lines(
                review(candidate, index != 0) for index, candidate in enumerate(first)
            )), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Accepted counts"):
                dpo_rejected.export_pairs(export_args)

            dpo_rejected.worker(worker_args)
            self.assertEqual(generate.call_count, 5)
            new, = [item for item in dpo_rejected.candidate_records(plan, output_dir).values() if item not in first]
            self.assertEqual(new["failure_mode"], first[0]["failure_mode"])
            with reviews_path.open("a", encoding="utf-8") as stream:
                stream.writelines(dpo_rejected.json_lines([review(new, True)]))

        dpo_rejected.export_pairs(export_args)
        pairs = [json.loads(line) for line in pairs_path.read_text().splitlines()]
        self.assertEqual(len(pairs), 4)
        self.assertNotIn(first[0]["id"], {pair["id"] for pair in pairs})
        for pair in pairs:
            self.assertEqual(pair["chosen"], self.pool[pair["id"]][2])
            self.assertEqual(set(pair), {"id", "prompt", "chosen", "rejected"})
