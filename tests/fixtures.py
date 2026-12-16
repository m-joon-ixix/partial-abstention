"""Synthetic benchmark records for the tests (no real data ships with the repository).

`sample_path()` writes 100 made-up records in the benchmark's schema (25 per answerability
class, one passage each, valid gold spans) to a temporary JSON file and returns its path.
"""

import atexit
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

CATEGORIES = {"3A0U": 3, "2A1U": 2, "1A2U": 1, "0A3U": 0}
_PATH = None


def synthetic_records(per_category=25):
    records = []
    for category, answerable_count in CATEGORIES.items():
        for k in range(per_category):
            n = len(records)
            facts = [f"Item {n}-{p} was made in workshop W{n}{p} in the year {1900 + n * 3 + p}." for p in range(3)]
            context = f"Synthetic passage {n}. " + " ".join(facts)
            mask = [p < answerable_count for p in range(3)]
            subquestions = []
            for p, answerable in enumerate(mask):
                if answerable:
                    answer = f"W{n}{p}"
                    question = f"In which workshop was item {n}-{p} made?"
                    answers = {"text": [answer], "answer_start": [context.index(answer)]}
                else:
                    question = f"Who painted item {n}-{p}?"
                    answers = {"text": [], "answer_start": []}
                subquestions.append({"source_id": f"synthetic-q{n}-{p}", "question": question,
                                     "answerable": answerable, "answers": answers})
            records.append({
                "id": f"synthetic-{n:03d}", "split": "train", "source_split": "train",
                "source_dataset": "synthetic", "source_revision": "none", "title": f"Synthetic {n}",
                "context_id": hashlib.sha256(context.encode()).hexdigest(), "context": context,
                "question": " and ".join(part["question"].rstrip("?") for part in subquestions) + "?",
                "subquestions": subquestions, "answerability_mask": mask,
                "num_answerable": answerable_count, "num_unanswerable": 3 - answerable_count,
                "category": category,
                "abstention_type": {3: "none", 0: "full"}.get(answerable_count, "partial"),
            })
    return records


def sample_path():
    """Path of a JSON file with the 100 synthetic records (created once per test run)."""
    global _PATH
    if _PATH is None:
        directory = tempfile.mkdtemp(prefix="partial-abstention-tests-")
        atexit.register(shutil.rmtree, directory, ignore_errors=True)
        _PATH = Path(directory) / "synthetic_100.json"
        _PATH.write_text(json.dumps(synthetic_records(), indent=1), encoding="utf-8")
    return _PATH
