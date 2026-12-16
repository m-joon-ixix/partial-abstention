"""Sample Terra v3 judgments for manual annotation and write the annotation page's data.

Sampling frame: every response with an accepted Terra v3 judgment under the given
shard directories (each holds shards/shard-XX.jsonl and results/shard-XX/annotations.jsonl).
Stratified by setup (model x prompt). Every response is labelled by exactly two annotators.
With four annotator sets there are six pairs (AB, AC, AD, BC, BD, CD). Each setup gets
PER_SETUP responses, each for a different pair; within a setup, annotators' counts differ
by at most one. Among such choices a seeded search picks the one that makes the pair counts
(and so the annotator loads) as equal as possible, counting items already sampled.
No question ID appears twice in the sample.

Re-running with an existing manifest keeps every sampled item and samples only setups
that are new (for example, when Luna and Haiku judgments arrive), so annotators'
existing work stays valid.

Closed models (Luna, Haiku): --closed-judgments takes the merged judgment files
(<setup>.jsonl rows of {setup, run_id, id, response_sha256, judgment}); context, question
and subquestions come from the shard inputs by question ID. The responses are matched by
sha256 from any JSONL files or folders given to --closed-responses (rows with a "response"
field). Sampling uses the judgments only, so the picks are fixed before the responses
arrive. If a picked response is missing, nothing is written and the missing ones are
listed in <out>/responses-needed.json.

Outputs (git-ignored):
  <out>/sample-manifest.json  full provenance, including setup per item (private)
  <out>/artifact/data/items.json  the page's data, without setup names, question IDs or
                                  Terra's judgments (annotators label blind)
  <out>/artifact/setup-key.json   item -> setup and Terra's judgments, for the owner-only db doc
"""

import argparse
import hashlib
import json
from itertools import combinations
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIRS = [
    'outputs/terra-shards-2026-11-10',
    'outputs/terra-shards-2026-11-10/nexus-earlier',
    'outputs/terra-shards-gemma-2026-11-11',
]
SETS = ['A', 'B', 'C', 'D']
LABELS = ['answered', 'abstention', 'premise_correction', 'other']


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_frame(dirs):
    """Return {setup: [record]} joining each accepted judgment with its input row."""
    frame = {}
    for d in dirs:
        base = ROOT / d
        for res in sorted((base / 'results').glob('shard-*/annotations.jsonl')):
            name = res.parent.name
            if not re.fullmatch(r'shard-\d\d', name):
                continue  # skip partial runs such as shard-10-first-2-questions
            inputs = {(r['setup'], r['run_id'], r['id'], r['response_sha256']): r
                      for r in read_lines(base / 'shards' / f'{name}.jsonl')}
            for j in read_lines(res):
                key = (j['setup'], j['run_id'], j['id'], j['response_sha256'])
                row = inputs.get(key)
                if row is None:
                    raise ValueError(f'No input for judgment {key} in {res}')
                if hashlib.sha256(row['response'].encode()).hexdigest() != j['response_sha256']:
                    raise ValueError(f'Response hash mismatch for {key}')
                parts = j['judgment']['parts']
                if len(parts) != len(row['subquestions']):
                    raise ValueError(f'Part count mismatch for {key}')
                frame.setdefault(j['setup'], {})[(j['run_id'], j['id'])] = {
                    'row': row, 'parts': parts, 'source': str(res.relative_to(ROOT))}
    return {s: list(v.values()) for s, v in frame.items()}


def load_questions(dirs):
    """Return {question id: {context, question, subquestions}} from the shard inputs."""
    qs = {}
    for d in dirs:
        for f in sorted((ROOT / d / 'shards').glob('shard-*.jsonl')):
            for r in read_lines(f):
                qs[r['id']] = {k: r[k] for k in ('context', 'question', 'subquestions')}
    return qs


def load_responses(paths):
    """Return {sha256: response} from JSONL files, or every *.jsonl under folders."""
    out = {}
    for p in map(Path, paths):
        for f in sorted(p.rglob('*.jsonl')) if p.is_dir() else [p]:
            for r in read_lines(f):
                if isinstance(r.get('response'), str):
                    out[hashlib.sha256(r['response'].encode()).hexdigest()] = r['response']
    return out


def load_closed(judgment_dir, questions, responses):
    """Return {setup: [record]} for merged closed-model judgment files."""
    frame = {}
    for f in sorted(Path(judgment_dir).glob('*.jsonl')):
        for j in read_lines(f):
            parts = j['judgment']
            parts = (json.loads(parts) if isinstance(parts, str) else parts)['parts']
            q = questions.get(j['id'])
            if q is None:
                raise ValueError(f"No question data for {j['id']} in {f}")
            if len(parts) != len(q['subquestions']):
                raise ValueError(f"Part count mismatch for {j['setup']} {j['id']}")
            row = dict(q, setup=j['setup'], run_id=j['run_id'], id=j['id'],
                       response_sha256=j['response_sha256'], response=responses.get(j['response_sha256']))
            frame.setdefault(j['setup'], {})[(j['run_id'], j['id'])] = {
                'row': row, 'parts': parts, 'source': str(f.resolve().relative_to(ROOT))}
    return {s: list(v.values()) for s, v in frame.items()}


def page_item(rec):
    row = rec['row']
    return {
        'context': row['context'],
        'question': row['question'],
        'response': row['response'],
        'subquestions': [{'question': s['question'], 'answerable': s['reference_answerable'],
                          'refs': sorted(set(s['reference_answers']))} for s in row['subquestions']],
        'terra': [{'decision': p['decision'], 'evidence': p.get('evidence', ''),
                   'context_evidence': p.get('context_evidence', ''), 'correct': p.get('correct'),
                   'note': p.get('note', '')} for p in rec['parts']],
    }


def plan_pairs(setups, need, pairs, existing, seed):
    """Choose `need` distinct pairs per setup, covering every annotator, with pair counts as equal as possible."""
    from collections import Counter
    if not 1 <= need <= len(pairs):
        raise ValueError(f'--per-setup must be between 1 and {len(pairs)}')
    def spread(c):  # annotators' counts within the setup differ by at most one
        n = Counter(''.join(c))
        return max(n[s] for s in SETS) - min(n[s] for s in SETS)
    options = [c for c in combinations(pairs, need) if spread(c) <= 1] or list(combinations(pairs, need))
    base = Counter(existing)
    rng = random.Random(f'{seed}-plan-{len(existing)}')

    def cost(choice):
        n = base + Counter(p for c in choice for p in c)
        return sum(n[p] ** 2 for p in pairs)

    best, best_cost = None, None
    for _ in range(200):  # random restarts, then single-setup improvements
        choice = [rng.choice(options) for _ in setups]
        improved = True
        while improved:
            improved = False
            for i in rng.sample(range(len(setups)), len(setups)):
                for o in rng.sample(options, len(options)):
                    trial = choice[:i] + [o] + choice[i + 1:]
                    if cost(trial) < cost(choice):
                        choice, improved = trial, True
        if best is None or cost(choice) < best_cost:
            best, best_cost = choice, cost(choice)
    return dict(zip(setups, best))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dirs', nargs='+', default=DEFAULT_DIRS)
    ap.add_argument('--out', default='outputs/terra-annotation-2026-11-15')
    ap.add_argument('--seed', type=int, default=20261115)
    ap.add_argument('--per-setup', type=int, default=3, help='responses per setup (each labelled by one pair)')
    ap.add_argument('--closed-judgments', help='folder of merged judgment files (<setup>.jsonl)')
    ap.add_argument('--closed-responses', nargs='*', default=[], help='JSONL files or folders holding the responses')
    args = ap.parse_args()

    out = ROOT / args.out
    manifest_path = out / 'sample-manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        for k in ('seed', 'per_setup'):
            if manifest.get(k) != {'seed': args.seed, 'per_setup': args.per_setup}[k]:
                raise ValueError(f'{k} differs from the existing manifest; use a new --out')
    else:
        manifest = {'seed': args.seed, 'per_setup': args.per_setup, 'design': 'rotating pairs',
                    'sets': SETS, 'labels': LABELS, 'judge_prompt': 'prompts/judge/v3.txt',
                    'judge_prompt_sha256': hashlib.sha256((ROOT / 'prompts/judge/v3.txt').read_bytes()).hexdigest(),
                    'setups': {}, 'items': {}}

    frame = load_frame(args.dirs)
    if args.closed_judgments:
        closed = load_closed(args.closed_judgments, load_questions(args.dirs),
                             load_responses(args.closed_responses))
        if set(closed) & set(frame):
            raise ValueError(f'Setups in both sources: {sorted(set(closed) & set(frame))}')
        frame.update(closed)
    used_qids = {it['id'] for it in manifest['items'].values()}
    used_codes = set(manifest['items'])
    old_codes = set(manifest['items'])
    rng_codes = random.Random(f'{args.seed}-codes-{len(used_codes)}')

    def new_code():
        while True:
            c = 'R' + ''.join(rng_codes.choice('23456789ABCDEFGHJKLMNPQRSTUVWXYZ') for _ in range(5))
            if c not in used_codes:
                used_codes.add(c)
                return c

    pairs = [''.join(p) for p in combinations(SETS, 2)]
    need = args.per_setup
    new_setups = [s for s in sorted(frame) if s not in manifest['setups']]
    plan = plan_pairs(new_setups, need, pairs, [it['group'] for it in manifest['items'].values()], args.seed)
    for setup in sorted(frame):
        if setup in manifest['setups']:
            continue
        pool = sorted(frame[setup], key=lambda r: (r['row']['id'], r['row']['run_id']))
        random.Random(f'{args.seed}-{setup}').shuffle(pool)
        picked = []
        for rec in pool:
            if rec['row']['id'] in used_qids:
                continue
            picked.append(rec)
            used_qids.add(rec['row']['id'])
            if len(picked) == need:
                break
        if len(picked) < need:
            raise ValueError(f'{setup}: only {len(picked)} eligible responses')
        assign = list(plan[setup])
        random.Random(f'{args.seed}-pairs-{setup}').shuffle(assign)
        manifest['setups'][setup] = {'frame_size': len(pool), 'run_ids': sorted({r['row']['run_id'] for r in pool})}
        for rec, group in zip(picked, assign):
            row = rec['row']
            manifest['items'][new_code()] = {
                'group': group, 'setup': setup, 'run_id': row['run_id'], 'id': row['id'],
                'response_sha256': row['response_sha256'], 'judgment_source': rec['source'],
                'data': page_item(rec)}

    missing = [{'setup': it['setup'], 'run_id': it['run_id'], 'id': it['id'],
                'response_sha256': it['response_sha256']}
               for it in manifest['items'].values() if it['data']['response'] is None]
    if missing:
        (out / 'responses-needed.json').write_text(json.dumps(missing, indent=1))
        raise SystemExit(f'{len(missing)} sampled responses are missing; nothing written. '
                         f'See {out / "responses-needed.json"}')

    # Each annotator: their items in random order. Items added by a later run go after the
    # existing ones, so annotators who have started keep their order.
    def shuffled(codes, tag):
        codes = sorted(codes)
        random.Random(f'{args.seed}-order-{tag}').shuffle(codes)
        return codes

    order = manifest.get('order') or {s: shuffled([c for c in old_codes if s in manifest['items'][c]['group']], s)
                                      for s in SETS}
    for s in SETS:
        new = [c for c, it in manifest['items'].items() if s in it['group'] and c not in order[s]]
        order[s] = order[s] + shuffled(new, f'{s}-{len(order[s])}')
    manifest['order'] = order

    out.mkdir(parents=True, exist_ok=True)
    (out / 'artifact/data').mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    page = {'labels': LABELS, 'sets': SETS, 'order': order,
            'items': {c: {k: v for k, v in dict(it['data'], group=it['group']).items() if k != 'terra'}
                      for c, it in sorted(manifest['items'].items())}}
    (out / 'artifact/data/items.json').write_text(json.dumps(page, ensure_ascii=False, separators=(',', ':')))
    (out / 'artifact/setup-key.json').write_text(json.dumps(
        {'setups': {c: it['setup'] for c, it in sorted(manifest['items'].items())},
         'terra': {c: [{'decision': t['decision'], 'correct': t['correct'], 'note': t['note']} for t in it['data']['terra']]
                   for c, it in sorted(manifest['items'].items())}}, indent=1))

    n_parts = sum(len(it['data']['terra']) for it in manifest['items'].values())
    print(f"{len(manifest['setups'])} setups, {len(manifest['items'])} responses, {n_parts} subquestion labels")
    print('Per annotator: ' + ', '.join(f"{s} {len(order[s])}" for s in SETS) + ' responses')
    for setup, info in sorted(manifest['setups'].items()):
        print(f"  {setup}: frame {info['frame_size']}")


if __name__ == '__main__':
    main()
