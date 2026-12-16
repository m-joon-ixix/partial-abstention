import json
import tempfile
import unittest
from pathlib import Path

from data_prep.common import completed_attempt, format_checks, refinement_prompt


class RefinementCommonTests(unittest.TestCase):
    def test_prompt_excludes_context_labels_and_gold(self):
        row = {"context": "HIDDEN_PASSAGE", "answerability_mask": [True, False, False],
               "subquestions": [{"question": f"Question {i}?", "answers": "HIDDEN_GOLD"}
                                for i in range(3)]}
        prompt = refinement_prompt(row, "Rewrite these: {questions_json}")
        self.assertNotIn("HIDDEN", prompt)
        self.assertNotIn("answerability_mask", prompt)
        self.assertLess(prompt.index("Question 0"), prompt.index("Question 1"))
        self.assertLess(prompt.index("Question 1"), prompt.index("Question 2"))

    def test_multiple_questions_and_lists_fail_format_checks(self):
        self.assertTrue(all(format_checks("Who built it, where, and when?").values()))
        self.assertFalse(all(format_checks("Who? Where? When?").values()))
        self.assertFalse(all(format_checks("1. Who built it, where, and when?").values()))

    def test_quoted_title_punctuation_is_not_an_additional_question(self):
        for title in ('"Walking in Fresno?"', '“Walking in Fresno?”', "'Walking in Fresno?'", '«Walking in Fresno?»'):
            question = f"In what town did Bill Aiken grow up, who was his adopted mother, and who recorded {title}?"
            self.assertTrue(all(format_checks(question).values()), question)

    def test_quotes_do_not_hide_extra_questions_or_confuse_apostrophes(self):
        for question in ('Who grew up there? Who recorded "Walking in Fresno?"?',
                         'Who recorded "Walking in Fresno? And where?',
                         "What's Bill's birthplace? Who adopted him?",
                         '"Who grew up there, who adopted him, and who recorded it?"'):
            self.assertFalse(all(format_checks(question).values()), question)
        self.assertTrue(all(format_checks("What's Bill's birthplace, who adopted him, and who recorded it?").values()))

    def test_cached_generation_with_different_effort_is_not_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            attempt = base / "attempt-01"
            attempt.mkdir()
            metadata = {"status": "completed", "model_requested": "gpt-6.1-terra",
                        "reasoning_effort_requested": "high", "prompt_sha256": "prompt",
                        "memory_use": False, "memory_generation": False, "tool_use_detected": False}
            (attempt / "metadata.json").write_text(json.dumps(metadata))
            (attempt / "output.txt").write_text("Question?")
            with self.assertRaisesRegex(ValueError, "configuration"):
                completed_attempt(base, "prompt", "gpt-6.1-terra")


if __name__ == "__main__":
    unittest.main()
