"""Shared question-refinement prompts, checks, and resumable run lookup."""

import hashlib
import json
import re
from pathlib import Path

EFFORT = "medium"
TEMPLATE = Path(__file__).resolve().parents[1] / "prompts/refine_question_v1.txt"


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def refinement_prompt(row, template):
    questions = [part["question"] for part in row["subquestions"]]
    if len(questions) != 3:
        raise ValueError("Exactly three source subquestions are required")
    return template.replace("{questions_json}", json.dumps(questions, ensure_ascii=False, indent=2))


def question_marks_outside_quotes(text):
    """Ignore punctuation inside balanced quotations, such as song titles.

    Match complete spans only: an unmatched opening quote cannot hide multiple
    questions. Word-internal apostrophes are not quotation delimiters.
    """
    quoted = re.compile(
        r'"(?:\\.|[^"\\\n])*"|“[^”\n]*”|«[^»\n]*»|‘[^’\n]*’|'
        r"(?<!\w)'(?:\w'\w|[^'\n])*'(?!\w)"
    )
    unquoted = quoted.sub("", text)
    return unquoted.count("?")


def format_checks(question):
    stripped = question.strip()
    return {
        "nonempty": bool(stripped),
        "one_question_mark_at_end": stripped.endswith("?") and question_marks_outside_quotes(stripped) == 1,
        "single_line": "\n" not in stripped,
        "no_list_prefix": re.match(r"^(?:\d+[.)]|[-*])\s", stripped) is None,
        "no_code_fence": "```" not in stripped,
    }


def completed_attempt(base, prompt_hash, model):
    for attempt in sorted(base.glob("attempt-*"), reverse=True):
        path = attempt / "metadata.json"
        if not path.exists():
            continue
        metadata = json.loads(path.read_text())
        if metadata["status"] != "completed":
            continue
        if (metadata["model_requested"] != model or metadata["reasoning_effort_requested"] != EFFORT
                or metadata["prompt_sha256"] != prompt_hash or metadata["memory_use"]
                or metadata["memory_generation"] or metadata["tool_use_detected"]):
            raise ValueError("A saved generation does not match the controlled refinement configuration")
        return (attempt / "output.txt").read_text(), metadata, attempt
    return None
