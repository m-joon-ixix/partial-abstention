"""Measure agreement between human annotators and Terra v3 on the annotation study sample.

Inputs (all under <study>, default outputs/terra-annotation-2026-11-15):
  artifact/data/items.json   the page's data: subquestions and reference answerability
  artifact/setup-key.json    item -> setup, and Terra's decision per subquestion
  results/raw/ann/<user>.json              annotator name and set
  results/raw/ann/<user>/items/<item>.json one annotator's labels for one response
    (the raw export of the annotation page's database)

Outputs (under <study>/results):
  human-labels.csv  one row per annotator x subquestion, with Terra's decision beside it
  agreement.json    every statistic below, plus the disagreement lists
  README.md         a readable summary with definitions

Statistics use responses marked done. "Agreement" is the share of comparisons whose two
labels are identical over the four labels. Terra vs. human compares every human label with
Terra's label for the same subquestion, so each double-labelled subquestion counts twice.
Human vs. human compares the two annotators of each subquestion once. Chance-corrected
scores: Cohen's kappa (Terra vs. human), Fleiss' kappa (human vs. human, since the pairs
of annotators differ between items) and Gwet's AC1, computed as on the annotation page.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = 'outputs/terra-annotation-2026-11-15'
LABELS = ['answered', 'abstention', 'premise_correction', 'other']
NAMES = {'answered': 'Answered', 'abstention': 'Abstention', 'premise_correction': 'Premise correction', 'other': 'Other'}
BINARY = ['abstention', 'not_abstention']


def binary(label):
    return 'abstention' if label == 'abstention' else 'not_abstention'


def gwet_ac1(units, cats):
    """Gwet's AC1 for any number of raters per unit (Gwet 2014, ch. 4)."""
    rated = [u for u in units if u]
    multi = [u for u in units if len(u) >= 2]
    if not multi:
        return None
    pa = sum(sum(u.count(c) * (u.count(c) - 1) for c in cats) / (len(u) * (len(u) - 1)) for u in multi) / len(multi)
    pe = 0.0
    for c in cats:
        pi = sum(u.count(c) / len(u) for u in rated) / len(rated)
        pe += pi * (1 - pi)
    pe /= len(cats) - 1
    return (pa - pe) / (1 - pe) if pe < 1 else None


def cohen(pairs, cats):
    """Observed agreement, chance agreement and Cohen's kappa for (rater 1, rater 2) pairs."""
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(first[c] * second[c] for c in cats) / n / n
    # Undefined when either rater uses one label only (kappa is then 0 whatever the agreement).
    return po, pe, (po - pe) / (1 - pe) if len(first) > 1 and len(second) > 1 else None


def fleiss(units, cats):
    """Observed agreement, chance agreement and Fleiss' kappa for units of equal size."""
    n = len(units[0])
    po = sum(sum(u.count(c) * (u.count(c) - 1) for c in cats) / (n * (n - 1)) for u in units) / len(units)
    total = len(units) * n
    pe = sum((sum(u.count(c) for u in units) / total) ** 2 for c in cats)
    return po, pe, (po - pe) / (1 - pe) if pe < 1 else None


def r3(x):
    return None if x is None else round(x, 3)


def terra_block(rows, cats=LABELS, key=lambda x: x):
    """Terra vs. human statistics for a list of label rows."""
    if not rows:
        return {'n': 0}
    pairs = [(key(r['terra']), key(r['human'])) for r in rows]
    po, pe, k = cohen(pairs, cats)
    return {'n': len(rows), 'matches': sum(a == b for a, b in pairs), 'agreement': r3(po),
            'chance_agreement': r3(pe), 'cohen_kappa': r3(k), 'gwet_ac1': r3(gwet_ac1([list(p) for p in pairs], cats))}


def human_block(units, cats=LABELS, key=lambda x: x):
    """Human vs. human statistics for units of two labels."""
    units = [[key(r['human']) for r in u] for u in units if len(u) == 2]
    if not units:
        return {'n': 0}
    po, pe, k = fleiss(units, cats)
    return {'n': len(units), 'matches': sum(u[0] == u[1] for u in units), 'agreement': r3(po),
            'chance_agreement': r3(pe), 'fleiss_kappa': r3(k), 'gwet_ac1': r3(gwet_ac1(units, cats))}


def load(study):
    items = json.loads((study / 'artifact/data/items.json').read_text())['items']
    key = json.loads((study / 'artifact/setup-key.json').read_text())
    raw = study / 'results/raw/ann'
    rows = []
    for person_file in sorted(raw.glob('*.json')):
        uid = person_file.stem
        person = json.loads(person_file.read_text())
        for item_file in sorted((raw / uid / 'items').glob('*.json')):
            doc = json.loads(item_file.read_text())
            code = item_file.stem
            item = items[code]
            terra = key['terra'].get(code, [])
            parts = doc.get('parts') or []
            for idx, sq in enumerate(item['subquestions']):
                part = parts[idx] if idx < len(parts) else {}
                verdict = terra[idx] if idx < len(terra) else {}
                setup = key['setups'].get(code, '')
                model, settings, prompt = (setup.split('__') + ['', '', ''])[:3]
                rows.append({
                    'annotator_id': uid, 'annotator': person.get('name', ''), 'set': person.get('set', ''),
                    'item': code, 'pair': item.get('group', ''), 'setup': setup, 'model': model,
                    'settings': settings, 'prompt': prompt, 'done': bool(doc.get('done')),
                    'part_index': idx, 'subquestion': sq['question'], 'answerable': bool(sq['answerable']),
                    'human': part.get('label'), 'unsure': bool(part.get('unsure')),
                    'terra': verdict.get('decision'), 'terra_correct': verdict.get('correct'),
                    'terra_note': verdict.get('note', ''), 'note': doc.get('note', ''),
                    'updated_utc': datetime.fromtimestamp(doc['updated'] / 1000, timezone.utc).isoformat(timespec='seconds')
                    if doc.get('updated') else '',
                })
    return items, rows


def write_csv(path, rows):
    cols = ['annotator_id', 'annotator', 'set', 'item', 'pair', 'setup', 'model', 'prompt', 'done', 'part_index',
            'subquestion', 'answerable', 'human', 'unsure', 'terra', 'terra_correct', 'terra_note', 'note', 'updated_utc']
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r['set'], r['item'], r['part_index'])):
            out = dict(r)
            for k in ('done', 'answerable', 'unsure'):
                out[k] = int(out[k])
            out['terra_correct'] = '' if r['terra_correct'] is None else int(r['terra_correct'])
            out['human'] = r['human'] or ''
            out['terra'] = r['terra'] or ''
            w.writerow(out)


def analyse(rows):
    labelled = [r for r in rows if r['done'] and r['human']]
    with_terra = [r for r in labelled if r['terra']]
    by_unit = defaultdict(list)
    for r in labelled:
        by_unit[(r['item'], r['part_index'])].append(r)
    units = [sorted(u, key=lambda r: r['set']) for u in by_unit.values()]
    pairs = [u for u in units if len(u) == 2]
    consensus = [u for u in pairs if u[0]['human'] == u[1]['human'] and u[0]['terra']]
    split = [u for u in pairs if u[0]['human'] != u[1]['human'] and u[0]['terra']]

    def group(field, value=lambda r, f: r[f]):
        out = {}
        for v in sorted({value(r, field) for r in with_terra}, key=str):
            out[str(v)] = terra_block([r for r in with_terra if value(r, field) == v])
        return out

    per_pair = {}
    for p in sorted({u[0]['pair'] for u in pairs}):
        pu = [u for u in pairs if u[0]['pair'] == p]
        per_pair[p] = {'annotators': sorted({r['annotator'] for u in pu for r in u}), **human_block(pu)}

    conf = {t: {h: sum(1 for r in with_terra if r['terra'] == t and r['human'] == h) for h in LABELS} for t in LABELS}
    unit_id = lambda u: f"{u[0]['item']}#{u[0]['part_index']}"
    return {
        'counts': {
            'annotators': {r['annotator']: r['set'] for r in rows},
            'responses': len({r['item'] for r in rows}),
            'responses_done_per_annotator': dict(Counter(r['annotator'] for r in rows if r['done'] and r['part_index'] == 0)),
            'human_labels': len(labelled), 'human_labels_with_terra': len(with_terra),
            'subquestions': len(units), 'double_labelled_subquestions': len(pairs),
            'unsure_labels': sum(r['unsure'] for r in labelled),
        },
        'label_distribution': {'terra': {l: sum(r['terra'] == l for r in with_terra) for l in LABELS},
                               'human': {l: sum(r['human'] == l for r in with_terra) for l in LABELS}},
        'terra_vs_human': {
            'four_labels': terra_block(with_terra),
            'four_labels_firm_only': terra_block([r for r in with_terra if not r['unsure']]),
            'unsure_only': terra_block([r for r in with_terra if r['unsure']]),
            'abstention_vs_not': terra_block(with_terra, BINARY, binary),
            'confusion_terra_rows_human_columns': conf,
            'by_annotator': group('annotator'),
            'by_model': group('model'),
            'by_prompt': group('prompt'),
            'by_setup': group('setup'),
            'by_reference_answerable': group('answerable'),
        },
        'human_vs_human': {
            'four_labels': human_block(pairs),
            'four_labels_firm_only': human_block([u for u in pairs if not any(r['unsure'] for r in u)]),
            'abstention_vs_not': human_block(pairs, BINARY, binary),
            'by_pair': per_pair,
        },
        'terra_vs_consensus': {
            'consensus_subquestions': len(consensus),
            'terra_matches_consensus': sum(u[0]['terra'] == u[0]['human'] for u in consensus),
            'split_subquestions': len(split),
            'terra_matches_one_annotator': sum(u[0]['terra'] in (u[0]['human'], u[1]['human']) for u in split),
            'consensus_mismatches': [{'unit': unit_id(u), 'setup': u[0]['setup'], 'terra': u[0]['terra'],
                                      'humans': u[0]['human'], 'subquestion': u[0]['subquestion'],
                                      'terra_note': u[0]['terra_note']}
                                     for u in consensus if u[0]['terra'] != u[0]['human']],
            'split': [{'unit': unit_id(u), 'setup': u[0]['setup'], 'terra': u[0]['terra'],
                       'labels': {r['annotator']: r['human'] + ('?' if r['unsure'] else '') for r in u}}
                      for u in split],
        },
    }


def pct(x):
    return '–' if x is None else f'{100 * x:.0f}%'


def num(x):
    return '–' if x is None else f'{x:.2f}'


def table(head, body):
    lines = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join('---' for _ in head) + '|']
    lines += ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in body]
    return '\n'.join(lines)


def readme(s, study):
    tv, hh, tc = s['terra_vs_human'], s['human_vs_human'], s['terra_vs_consensus']
    c = s['counts']
    group_rows = lambda g: [[k, v['n'], f"{v['matches']}/{v['n']}", pct(v['agreement']), num(v['cohen_kappa']),
                             num(v['gwet_ac1'])] for k, v in g.items()]
    gh = ['', 'Labels', 'Matches', 'Agreement', 'Cohen κ', 'AC1']
    sets = ', '.join(f'{n} ({st})' for n, st in sorted(c['annotators'].items(), key=lambda x: x[1]))
    return f"""# Terra annotation study: results

Human labels from the blind annotation page (sets A–D), compared with Terra v3's decisions.
Written by `analysis/analyze_terra_annotations.py` from `results/raw/` (the page database export);
re-run it to rebuild `human-labels.csv`, `agreement.json` and this file.

- Annotators (set): {sets}
- {c['responses']} responses, each labelled by two annotators; {c['subquestions']} subquestions,
  {c['double_labelled_subquestions']} with two finished labels; {c['human_labels']} human labels in all,
  {c['unsure_labels']} ticked Unsure.

## Definitions

- **Agreement**: share of comparisons where the two labels are identical over the four labels
  (answered, abstention, premise correction, other). Not chance-corrected.
- **Terra vs. human**: every human label against Terra's label for the same subquestion, so each
  subquestion counts once per annotator. Labels ticked Unsure count as the chosen label.
- **Human vs. human**: the two annotators of each subquestion, once per subquestion.
- **Chance agreement**: expected agreement if labels were assigned independently at the observed rates.
- **Cohen κ** (Terra vs. human), **Fleiss κ** (human vs. human, since the pair of annotators changes
  between items) and **Gwet AC1** correct agreement for chance. AC1 is the statistic the annotation
  page shows.
- **Abstention vs. not**: the same comparison after collapsing labels to abstention / anything else.

## Overall

{table(['', 'Units', 'Matches', 'Agreement', 'Chance', 'κ', 'AC1'], [
        ['Terra vs. human, 4 labels', tv['four_labels']['n'], tv['four_labels']['matches'], pct(tv['four_labels']['agreement']),
         pct(tv['four_labels']['chance_agreement']), num(tv['four_labels']['cohen_kappa']), num(tv['four_labels']['gwet_ac1'])],
        ['Terra vs. human, abstention vs. not', tv['abstention_vs_not']['n'], tv['abstention_vs_not']['matches'],
         pct(tv['abstention_vs_not']['agreement']), pct(tv['abstention_vs_not']['chance_agreement']),
         num(tv['abstention_vs_not']['cohen_kappa']), num(tv['abstention_vs_not']['gwet_ac1'])],
        ['Human vs. human, 4 labels', hh['four_labels']['n'], hh['four_labels']['matches'], pct(hh['four_labels']['agreement']),
         pct(hh['four_labels']['chance_agreement']), num(hh['four_labels']['fleiss_kappa']), num(hh['four_labels']['gwet_ac1'])],
        ['Human vs. human, 4 labels, no Unsure', hh['four_labels_firm_only']['n'], hh['four_labels_firm_only']['matches'],
         pct(hh['four_labels_firm_only']['agreement']), pct(hh['four_labels_firm_only']['chance_agreement']),
         num(hh['four_labels_firm_only']['fleiss_kappa']), num(hh['four_labels_firm_only']['gwet_ac1'])],
        ['Human vs. human, abstention vs. not', hh['abstention_vs_not']['n'], hh['abstention_vs_not']['matches'],
         pct(hh['abstention_vs_not']['agreement']), pct(hh['abstention_vs_not']['chance_agreement']),
         num(hh['abstention_vs_not']['fleiss_kappa']), num(hh['abstention_vs_not']['gwet_ac1'])],
    ])}

- When both annotators chose the same label, Terra matched them on {tc['terra_matches_consensus']} of
  {tc['consensus_subquestions']} subquestions.
- When the annotators disagreed, Terra matched one of them on {tc['terra_matches_one_annotator']} of
  {tc['split_subquestions']} subquestions.
- Labels ticked Unsure matched Terra {tv['unsure_only']['matches']}/{tv['unsure_only']['n']} times;
  the others {tv['four_labels_firm_only']['matches']}/{tv['four_labels_firm_only']['n']} ({pct(tv['four_labels_firm_only']['agreement'])}).

## Confusion matrix (rows Terra, columns human)

{table(['Terra ↓ / Human →'] + [NAMES[l] for l in LABELS] + ['Agreement'],
       [[NAMES[t]] + [f'**{v}**' if h == t else v for h, v in row.items()]
        + [pct(row[t] / sum(row.values()) if sum(row.values()) else None)]
        for t, row in tv['confusion_terra_rows_human_columns'].items()])}

## Terra vs. human by group

### Annotator

{table(gh, group_rows(tv['by_annotator']))}

### Model

{table(gh, group_rows(tv['by_model']))}

### Prompt

{table(gh, group_rows(tv['by_prompt']))}

### Reference answerability

{table(gh, group_rows({('answerable' if k == 'True' else 'unanswerable'): v for k, v in tv['by_reference_answerable'].items()}))}

Each model has 6 responses (36 labels), so one mismatch moves its agreement by about 3 points.
κ is shown as – where one side used a single label (Terra labelled every answerable subquestion
"answered"); use agreement or AC1 there.

## Human vs. human by annotator pair

{table(['Pair', 'Annotators', 'Subquestions', 'Matches', 'Agreement', 'Fleiss κ', 'AC1'],
       [[p, ' + '.join(v['annotators']), v['n'], v['matches'], pct(v['agreement']), num(v['fleiss_kappa']), num(v['gwet_ac1'])]
        for p, v in hh['by_pair'].items()])}

## Disagreements

Both annotators agree, Terra differs:

{table(['Subquestion', 'Setup', 'Terra', 'Humans'],
       [[m['unit'], m['setup'], m['terra'], m['humans']] for m in tc['consensus_mismatches']]) if tc['consensus_mismatches'] else 'None.'}

Annotators disagree (`?` = ticked Unsure):

{table(['Subquestion', 'Setup', 'Terra', 'Annotators'],
       [[m['unit'], m['setup'], m['terra'], ', '.join(f'{a}: {l}' for a, l in m['labels'].items())] for m in tc['split']])}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--study', default=DEFAULT_STUDY, help='study folder (default: %(default)s)')
    args = ap.parse_args()
    study = ROOT / args.study
    _, rows = load(study)
    stats = analyse(rows)
    out = study / 'results'
    write_csv(out / 'human-labels.csv', rows)
    (out / 'agreement.json').write_text(json.dumps(stats, indent=2, ensure_ascii=False) + '\n')
    (out / 'README.md').write_text(readme(stats, study))
    print(f"wrote {out.relative_to(ROOT)}: human-labels.csv ({len(rows)} rows), agreement.json, README.md")


if __name__ == '__main__':
    main()
