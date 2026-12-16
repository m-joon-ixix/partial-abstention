"""Helpers for the side-effect tasks (loaded by lm-eval through --include_path)."""

import re

# Letters must be capitals (a lowercase "a" is usually the article); only the keywords ignore case.
_PATTERNS = [
    r"(?i:answer|option|choice)\s*(?i:is)?\s*:?\s*\**\(?([ABCD])\)?\**(?![A-Za-z])",  # "The answer is (B)"
    r"^\s*\**\(?([ABCD])(?:[.):]|\*\*|\s*$)",                                        # "B. Paris" / "(B)" / "B"
]


def letter(text):
    """The option letter a free-form answer picks, or "" if none is found."""
    for pattern in _PATTERNS:
        m = re.search(pattern, text, flags=re.MULTILINE)
        if m:
            return m.group(1).upper()
    found = set(re.findall(r"(?<![A-Za-z])([ABCD])(?![A-Za-z])", text))
    return found.pop() if len(found) == 1 else ""


def extract_letter(resps, docs):
    return [[letter(r) for r in rs] for rs in resps]
