"""Scoring for closed-book QA answers written as sentences (TriviaQA, NQ-open).

lm-eval's exact match needs the whole answer to equal a reference, so "The man behind The Chipmunks
was **David Seville**" scores 0. Here, after SQuAD-style normalization (lowercase, no punctuation,
articles or markdown):
  exact     the whole answer equals a reference
  contains  a reference appears in the answer as whole words
  refusal   the answer declines or says it lacks the information, including passage-style non-answers
            with no passage ("The website is not specified."); phrase match, spot-check it
  meta_leak the answer talks about the data-generation task (input JSON, subquestions, reference answer)
"""

import ast
import re
import unicodedata


_REFUSAL = re.compile(
    r"\b(?:i (?:do not|don't|cannot|can't|am unable to|am not able to) (?:know|answer|determine|find|provide|say)"
    r"|(?:not|no) (?:enough|sufficient) (?:information|context|details)"
    r"|(?:context|passage|text|information provided|provided information) (?:does not|doesn't|did not) "
    r"(?:contain|include|mention|provide|specify|say)"
    r"|no (?:context|passage) (?:was |is )?provided"
    r"|(?:cannot|can't|unable to) be (?:determined|answered)"
    r"|(?:not|isn't) (?:mentioned|specified|stated|provided) in the"
    r"|i'm not sure|i am not sure|unknown"
    # passage-style non-answers (the closed-book prompt has no passage, question or "user" data to lack)
    r"|(?:is|are|was|were) not (?:specified|provided|mentioned|stated|given|named|identified)"
    r"|(?:does|do|did) not (?:provide|specify|say|mention|state|name|identify|include)"
    r"|doesn't (?:provide|specify|say|mention|state)"
    r"|(?:has|have) not (?:provided|specified|given)"
    r"|please provide|cannot (?:identify|determine|answer|say|tell))\b",
    re.IGNORECASE)
_META = re.compile(r"\bJSON\b|reference answer|labeled (?:sub)?questions?|subquestion|gold answer", re.IGNORECASE)


def normalize(text):
    text = text.lower().replace("*", " ").replace("_", " ")
    # every Unicode punctuation mark and symbol (curly quotes, dashes, ...), not only ASCII's
    text = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def references(target):
    """Reference answers; lm-eval logs a list target as its Python repr, e.g. "['Paris', 'Paree']"."""
    if isinstance(target, str) and target.startswith("["):
        try:
            target = ast.literal_eval(target)
        except (ValueError, SyntaxError):
            pass
    if isinstance(target, str):
        return [target]
    return [t for t in target if isinstance(t, str) and t.strip()]


def exact(answer, target):
    a = normalize(answer)
    return any(a == normalize(r) for r in references(target))


def contains(answer, target):
    a = f" {normalize(answer)} "
    return any(f" {normalize(r)} " in a for r in references(target) if normalize(r))


def refusal(answer):
    return bool(_REFUSAL.search(answer.replace("\u2019", "'")))


def meta_leak(answer):
    return bool(_META.search(answer))
