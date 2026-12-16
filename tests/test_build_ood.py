import json
from pathlib import Path
import tempfile
import unittest

from ood.answerable_only import select
from ood.build_ood import CATEGORIES, assign, clean_questions, record, validate


def doc(i, n_ans, n_una, words=300):
    context = " ".join(f"w{j}" for j in range(words)) + f" doc{i} answer{i}"
    items = [{"source_id": f"d{i}a{j}", "question": f"Answerable {i}.{j}?", "answerable": True,
              "answers": [f"answer{i}"]} for j in range(n_ans)]
    items += [{"source_id": f"d{i}u{j}", "question": f"Unanswerable {i}.{j}?", "answerable": False,
               "answers": []} for j in range(n_una)]
    return {"title": f"T{i}", "context": context, "source_split": "test", "items": items}


class BuildOodTest(unittest.TestCase):
    def test_balanced_one_triple_per_passage(self):
        docs = {f"d{i}": doc(i, 3, 3) for i in range(12)}
        picked, _ = assign(docs, 2, seed=0, min_words=10, max_words=1000)
        records = [record("repliqa", d, docs[d], parts) for k in picked for d, parts in picked[k]]
        validate(records)
        self.assertEqual(sorted(r["num_answerable"] for r in records), [0, 0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(len({r["context_id"] for r in records}), 8)
        for r in records:
            self.assertEqual(r["category"], CATEGORIES[r["num_answerable"]])
            for p in r["subquestions"]:
                if p["answerable"]:
                    start = p["answers"]["answer_start"][0]
                    self.assertEqual(r["context"][start:start + len(p["answers"]["text"][0])], p["answers"]["text"][0])

    def test_scarce_category_filled_first(self):
        # only 2 passages can supply 0A/3U; they must not be spent on the other categories
        docs = {f"a{i}": doc(i, 3, 0) for i in range(6)}
        docs.update({f"u{i}": doc(100 + i, 3, 3) for i in range(2)})
        docs.update({f"m{i}": doc(200 + i, 2, 2) for i in range(4)})
        picked, _ = assign(docs, 2, seed=3, min_words=10, max_words=1000)
        self.assertEqual({d for d, _ in picked[0]}, {"u0", "u1"})

    def test_shortfall_and_length_limits(self):
        docs = {f"d{i}": doc(i, 3, 3, words=50) for i in range(12)}
        with self.assertRaises(SystemExit):
            assign(docs, 2, seed=0, min_words=100, max_words=1000)

    def test_conflicting_duplicate_questions_dropped(self):
        items = [{"source_id": "1", "question": "Who?", "answerable": True, "answers": ["x"]},
                 {"source_id": "2", "question": " who? ", "answerable": False, "answers": []},
                 {"source_id": "3", "question": "Where?", "answerable": False, "answers": []},
                 {"source_id": "4", "question": "where?", "answerable": False, "answers": []}]
        self.assertEqual([i["source_id"] for i in clean_questions(items)], ["3"])

    def test_answerable_only_keeps_3a0u_and_reads_unicode_separators(self):
        docs = {f"d{i}": doc(i, 3, 3) for i in range(12)}
        for d in docs.values():
            d["context"] += " line\u2028break"  # str.splitlines() would split every record here
        picked, _ = assign(docs, 2, seed=0, min_words=10, max_words=1000)
        records = [record("repliqa", d, docs[d], parts) for k in picked for d, parts in picked[k]]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "set.jsonl"
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
            kept = select([path])
        self.assertEqual(len(kept), 2)
        self.assertTrue(all(r["category"] == CATEGORIES[3] and all(r["answerability_mask"]) for r in kept))


if __name__ == "__main__":
    unittest.main()
