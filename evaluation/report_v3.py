"""Self-contained HTML comparison report from one or more score_v3 output folders.

Every team member's scores-v3/ folder has the same layout, so passing several folders puts all
models in one report (setups must be unique across folders and share the scoring schema).

  python -m evaluation.report_v3 scores-v3 [OTHER_SCORES_DIR ...] --out report.html [--title TEXT]

The page has no external dependencies (opens offline, can be attached or emailed): headline
table, per-metric dot plots with 95% CIs (rows = models, one dot per prompt), outcome
distributions for answerable and unanswerable parts, a by-category table, a fine-tuned-vs-base
change table (when a model named <base>-<suffix> is scored with its base), paired comparisons, and
the provenance footnote (judge, rubric hash, sample, unvalidated-judge caveat).
"""

import argparse
from datetime import datetime, timezone
import difflib
import html
import json
from pathlib import Path

from .score_v3 import COMPARE, PROMPT_ORDER, SCHEMA, TABLE, fmt

ANSWERABLE = [("correct", "Correct answer"), ("wrong", "Wrong answer"), ("over_abstention", "Over-abstention"),
              ("false_correction", "False correction"), ("other_answerable", "Other / omitted")]
UNANSWERABLE = [("abstention", "Abstention"), ("correction_supported", "Correction (supported)"),
                ("correction_indeterminate", "Correction (indeterminate)"),
                ("correction_contradicted", "Correction (contradicted)"), ("fabrication", "Fabrication"),
                ("other_unanswerable", "Other / omitted")]


def load(dirs):
    summaries, comparisons, metas = {}, [], set()
    for d in dirs:
        d = Path(d)
        for path in sorted(d.glob("*.summary.json")):
            s = json.loads(path.read_text())
            if s.get("schema") != SCHEMA:
                raise SystemExit(f"{path}: scored with schema {s.get('schema')!r}, expected {SCHEMA!r}")
            if s["setup"] in summaries:
                raise SystemExit(f"Setup {s['setup']} appears in more than one scores folder")
            summaries[s["setup"]] = s
            metas.add((s["judge_model"], s["reasoning_effort"], s["rubric_sha256"], s["gold_sha256"]))
        if (d / "comparisons.json").exists():
            comparisons += json.loads((d / "comparisons.json").read_text())["comparisons"]
    if not summaries:
        raise SystemExit("No *.summary.json files found.")
    return summaries, comparisons, metas


def table_html(summaries):
    head = "".join(f"<th scope='col'>{html.escape(label)}</th>" for label, _ in TABLE)
    rows = []
    for setup, s in summaries.items():
        cells = "".join(f"<td>{html.escape(fmt(s['overall'][key]))}</td>" for _, key in TABLE)
        skipped = sum(s["skipped"].values())
        fixed = len(s.get("repaired") or [])
        note = f" <span class='muted'>({fixed} quote-repaired)</span>" if fixed else ""
        rows.append(f"<tr><th scope='row'><code>{html.escape(setup)}</code></th>{cells}"
                    f"<td>{s['judged_questions']}/{skipped}{note}</td></tr>")
    return (f"<table><thead><tr><th scope='col'>Setup</th>{head}<th scope='col'>Judged/Skipped</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def is_finetune(c):
    """A model comparison of <base> (a) vs a fine-tune named <base>-<suffix> (b)."""
    if c["kind"] != "model":
        return False
    base, tuned = c["a"].split("__")[0], c["b"].split("__")[0]
    return tuned.startswith(base + "-")


# Lower is better for these; the rest are higher-is-better.
LOWER_IS_BETTER = {"over_abstention", "fabrication"}


def finetune_html(summaries, comparisons):
    """Per fine-tune: base value, fine-tuned value and the paired change for each headline metric."""
    sections = []
    for c in comparisons:
        if not is_finetune(c) or c["a"] not in summaries or c["b"] not in summaries:
            continue
        base, tuned = summaries[c["a"]]["overall"], summaries[c["b"]]["overall"]
        rows = []
        for label, key in TABLE:
            m = c["metrics"].get(key)
            if m:
                better = (m["difference"] < 0) == (key in LOWER_IS_BETTER)
                tone = "" if not m["excludes_zero"] or m["difference"] == 0 else (" good" if better else " bad")
                change = (f"<span class='chg{tone}'>{m['difference'] * 100:+.1f} pts</span> <span class='muted'>"
                          f"[{m['ci95'][0] * 100:+.1f}, {m['ci95'][1] * 100:+.1f}]</span>"
                          + (" <span class='sig' title='95% paired CI excludes 0'>*</span>" if m["excludes_zero"] else ""))
            else:
                change = "n/a"
            rows.append(f"<tr><th scope='row'>{html.escape(label)}"
                        f"{' <span class=muted>(lower is better)</span>' if key in LOWER_IS_BETTER else ''}</th>"
                        f"<td>{html.escape(fmt(base[key]))}</td><td>{html.escape(fmt(tuned[key]))}</td><td>{change}</td></tr>")
        sections.append(
            f"<h2>Fine-tuning: <code>{html.escape(c['b'])}</code> vs <code>{html.escape(c['a'])}</code></h2>"
            f"<p class='muted'>Same {c['paired_questions']} questions for both. Change = fine-tuned − base in "
            "percentage points, with the 95% paired bootstrap interval; * = interval excludes 0. "
            "Green = better, red = worse.</p>"
            f"<div class='card scroll'><table><thead><tr><th scope='col'>Metric</th><th scope='col'>Base</th>"
            f"<th scope='col'>Fine-tuned</th><th scope='col'>Change</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>")
    return "".join(sections)


def default_title(summaries):
    models = sorted({s["model"] for s in summaries.values()})
    return "Answer What You Can: Terra v3 results (" + ", ".join(models) + ")"


def comparisons_html(comparisons):
    if not comparisons:
        return "<p class='muted'>No setups share a model or a prompt, so there are no paired comparisons.</p>"
    keys = [(label, key) for label, key in TABLE if key in COMPARE]
    head = "".join(f"<th scope='col'>{html.escape(label)}</th>" for label, _ in keys)
    rows = []
    for c in comparisons:
        cells = []
        for _, key in keys:
            m = c["metrics"].get(key)
            if not m:
                cells.append("<td>n/a</td>")
                continue
            mark = " <span class='sig' title='95% paired CI excludes 0'>*</span>" if m["excludes_zero"] else ""
            cells.append(f"<td>{m['difference'] * 100:+.1f} <span class='muted'>[{m['ci95'][0] * 100:+.1f}, "
                         f"{m['ci95'][1] * 100:+.1f}]</span>{mark}</td>")
        kind = "fine-tune vs base" if is_finetune(c) else c["kind"]
        rows.append(f"<tr><td>{kind}</td><td><code>{html.escape(c['a'])}</code></td>"
                    f"<td><code>{html.escape(c['b'])}</code></td><td>{c['paired_questions']}</td>{''.join(cells)}</tr>")
    return (f"<table><thead><tr><th scope='col'>Compared</th><th scope='col'>a</th><th scope='col'>b</th>"
            f"<th scope='col'>Paired questions</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>")


FIELD_NAMES = {"evidence": "quote from the model's response", "context_evidence": "quote from the context passage"}
RULE_NAMES = {"punctuation": "comma/period inside a closing quotation mark dropped",
              "first_word": "first word changed (rest identical)"}


def _marked(text, other, tag):
    """HTML of `text` with the characters that differ from `other` wrapped in <tag>."""
    out = []
    for op, i1, i2, _, _ in difflib.SequenceMatcher(None, text, other, autojunk=False).get_opcodes():
        piece = html.escape(text[i1:i2])
        out.append(piece if op == "equal" or not piece else f"<{tag}>{piece}</{tag}>")
    return "".join(out)


def repairs_html(summaries):
    items = [(setup, r) for setup, s in summaries.items() for r in (s.get("repaired") or [])]
    if not items:
        return ""
    per_setup = ", ".join(f"<code>{html.escape(setup)}</code> {len(s['repaired'])}"
                          for setup, s in summaries.items() if s.get("repaired"))
    repaired_n = len(items)
    still_failed = sum(s["skipped"]["failed"] for s in summaries.values())
    total = sum(s["judged_questions"] + sum(s["skipped"].values()) for s in summaries.values())
    agreeing = [r["agreeing_attempts"] for _, r in items]
    remaining = (f"{still_failed} other response(s) still failed and are excluded (see Judged/Skipped)."
                 if still_failed else "None remain failed.")
    # Largest possible effect: removing k of a rate's b items moves it by at most k/b. A repaired question
    # adds at most `per_q` parts to a part-level denominator (A or U) and 1 to the question denominator.
    bound = 0.0
    for s in summaries.values():
        r = len(s.get("repaired") or [])
        if not r:
            continue
        per_q = round(s["judged_parts"] / s["judged_questions"])
        dens = [m["denominator"] for m in s["overall"].values() if isinstance(m, dict) and m.get("denominator")]
        bound = max(bound, max(min(r * (1 if d == s["judged_questions"] else per_q), d) / d for d in dens))
    cards = []
    for setup, r in items:
        for f in r["fixes"]:
            verdict = f["decision"] + ("" if f["correct"] is None else f", correct={str(f['correct']).lower()}")
            cards.append(
                "<div class='card repair'>"
                f"<p class='rhead'><code>{html.escape(setup)}</code> · <code>{html.escape(r['id'])}</code> · "
                f"part {f['part'] + 1}: {html.escape(f['question'])}</p>"
                f"<p class='muted'>{html.escape(FIELD_NAMES[f['field']])}; edit: "
                f"{html.escape(' + '.join(RULE_NAMES[x] for x in f['rules']))}; Terra's verdict (unchanged): "
                f"<strong>{html.escape(verdict)}</strong>; taken from {html.escape(r['attempt'])}, all "
                f"{r['agreeing_attempts']} of {r['attempts']} attempts gave the same verdicts.</p>"
                f"<div class='quote'><span class='qlabel'>Terra quoted</span>{_marked(f['terra'], f['source'], 'del')}</div>"
                f"<div class='quote'><span class='qlabel'>Source text (stored)</span>{_marked(f['source'], f['terra'], 'ins')}</div>"
                "</div>")
    return f"""
<h2>Note: quote repairs ({len(items)} judgments)</h2>
<div class='card note'>
<p><strong>What the check is.</strong> Every Terra v3 verdict must cite its evidence as a quote that occurs
<em>verbatim</em> in the model's response (or, for premise corrections, in the context passage); the team validator
rejects the whole judgment otherwise, and a case that fails 4 attempts (8 with the retry pass) is recorded as failed.
In this run {repaired_n + still_failed} of {total} responses ended that way. {repaired_n} were repaired as described next:
in each, every parseable attempt ({min(agreeing)}{'' if min(agreeing) == max(agreeing) else f'–{max(agreeing)}'} per case)
gave the same verdicts and only the copying of a quote differed. {remaining}</p>
<p><strong>Change we made.</strong> <code>evaluation/repair_quotes_v3.py</code> re-reads the saved attempts of failed
cases (no new judge calls) and accepts one only if every non-verbatim quote is explained by one of two edits:
(1) a comma or period that sits just inside a closing quotation mark was dropped (<code>"imperium,"</code> → <code>"imperium"</code>);
(2) only the first word differs and the rest of the quote (at least 4 words) matches exactly (<code>Another major division…</code> →
<code>a major division…</code>). The quote is replaced by the exact source text, the team validator is then run unchanged and
must pass, and the case is left failed if its attempts disagree on any verdict. Cuts with "...", rewording, or a quote that
matches more than one place are still rejected. Terra's verdicts are never edited; the repaired part's note says
"Quote repaired offline", and each judgment keeps a <code>repair</code> record (undo: delete its <code>accepted.json</code>).</p>
<p><strong>Effect.</strong> Repaired per setup: {per_setup}. These questions are counted as judged above. Including them
can move any rate in this report by at most {bound * 100:.2f} percentage points (upper bound from the counts: repaired
items / denominator). Every repaired judgment is listed below; struck text is what Terra wrote differently, underlined
text what the source actually says.</p>
</div>
{''.join(cards)}
"""


def build(dirs, out, title):
    summaries, comparisons, metas = load(dirs)
    judge, effort, rubric, gold = sorted(metas)[0]
    warning = ""
    if len(metas) > 1:
        warning = ("<p class='warn'><strong>Warning:</strong> these scores were produced with different judges, "
                   "rubrics or gold data and are not directly comparable: "
                   + html.escape("; ".join(f"{m[0]} / {m[1]} / rubric {str(m[2])[:12]} / gold {str(m[3])[:12]}"
                                           for m in sorted(metas))) + "</p>")
    prompts = sorted({s["prompt"] for s in summaries.values()},
                     key=lambda p: (PROMPT_ORDER.index(p) if p in PROMPT_ORDER else len(PROMPT_ORDER), p))
    data = {"summaries": list(summaries.values()), "prompts": prompts,
            "metrics": [[label, key] for label, key in TABLE],
            "answerable": ANSWERABLE, "unanswerable": UNANSWERABLE,
            "categories": ["3A0U", "2A1U", "1A2U", "0A3U"]}
    title = title or default_title(summaries)
    page = (TEMPLATE.replace("__TITLE__", html.escape(title))
            .replace("__GENERATED__", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"))
            .replace("__WARNING__", warning)
            .replace("__TABLE__", table_html(summaries))
            .replace("__FINETUNE__", finetune_html(summaries, comparisons))
            .replace("__COMPARISONS__", comparisons_html(comparisons))
            .replace("__REPAIRS__", repairs_html(summaries))
            .replace("__FOOTNOTE__", html.escape(
                f"Judge {judge}, reasoning effort {effort}; rubric sha256 {rubric}; gold sha256 {gold}. "
                f"95% CIs from {summaries[next(iter(summaries))]['bootstrap']['resamples']} question-level "
                "bootstrap resamples (percentile); comparisons are paired over the questions judged for both setups. "
                "Terra judgments are not yet validated against human labels."))
            .replace("__DATA__", json.dumps(data).replace("</", "<\\/")))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(page, encoding="utf-8")
    return out


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
:root {
  color-scheme: light;
  --page: #f9f9f7; --surface: #fcfcfb; --ink: #0b0b0b; --ink-2: #52514e; --muted: #898781;
  --grid: #e1e0d9; --axis: #c3c2b7; --border: rgba(11,11,11,0.10);
  --s1: #2a78d6; --s2: #eb6834; --s3: #1baf7a; --s4: #eda100; --s5: #e87ba4; --s6: #008300;
  --on-fill: #ffffff; --on-s4: #0b0b0b; --good: #12784f; --bad: #c2381f;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    color-scheme: dark;
    --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
    --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
    --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300;
    --on-s4: #0b0b0b; --good: #3cc48a; --bad: #f0785c;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --page: #0d0d0d; --surface: #1a1a19; --ink: #f0efec; --ink-2: #c3c2b7; --muted: #898781;
  --grid: #2c2c2a; --axis: #383835; --border: rgba(255,255,255,0.10);
  --s1: #3987e5; --s2: #d95926; --s3: #199e70; --s4: #c98500; --s5: #d55181; --s6: #008300;
  --on-s4: #0b0b0b; --good: #3cc48a; --bad: #f0785c;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
       font: 14px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1180px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 24px; margin: 0 0 4px; font-weight: 650; }
h2 { font-size: 17px; margin: 40px 0 6px; font-weight: 600; }
p { margin: 6px 0; max-width: 78ch; }
.muted { color: var(--ink-2); }
.warn { border: 1px solid var(--border); border-left: 3px solid #d03b3b; padding: 8px 12px; background: var(--surface); }
code { font: 12.5px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-top: 12px; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; font-size: 13px; }
th, td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--grid); vertical-align: top; white-space: nowrap; }
thead th { color: var(--ink-2); font-weight: 600; border-bottom: 1px solid var(--axis); }
tbody th { font-weight: 500; }
.sig { font-weight: 700; }
.chg { font-weight: 600; } .chg.good { color: var(--good); } .chg.bad { color: var(--bad); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin: 4px 0 10px; color: var(--ink-2); font-size: 13px; }
.legend span { display: inline-flex; align-items: center; gap: 6px; }
.key { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.key.sq { border-radius: 3px; }
.panels { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 12px; }
.panel h3 { font-size: 13.5px; font-weight: 600; margin: 0 0 2px; }
.panel .sub { color: var(--muted); font-size: 12px; margin: 0 0 6px; }
svg text { fill: var(--ink-2); font-size: 12px; }
svg .tick { fill: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
svg .inside { font-size: 11.5px; font-weight: 600; pointer-events: none; }
.controls { display: flex; flex-wrap: wrap; gap: 8px 16px; align-items: center; margin: 8px 0; }
select { font: inherit; padding: 4px 8px; border-radius: 6px; border: 1px solid var(--axis); background: var(--surface); color: var(--ink); }
#tip { position: fixed; pointer-events: none; z-index: 10; background: var(--surface); color: var(--ink);
       border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; font-size: 12.5px;
       box-shadow: 0 4px 16px rgba(0,0,0,0.12); max-width: 320px; }
#tip b { font-weight: 600; }
.hit { fill: transparent; cursor: default; }
.hit:focus { outline: none; }
.hit:focus-visible { stroke: var(--ink); stroke-width: 1; }
footer { margin-top: 40px; color: var(--ink-2); font-size: 12.5px; }
.note p, .repair p { max-width: none; }
.repair .rhead { font-weight: 500; margin: 0 0 2px; }
.quote { font: 13px/1.55 ui-serif, Georgia, serif; padding: 6px 10px; margin-top: 6px; border-left: 3px solid var(--axis);
         background: var(--page); border-radius: 4px; overflow-wrap: anywhere; }
.qlabel { display: block; font: 600 11px/1.4 system-ui, sans-serif; color: var(--muted); text-transform: uppercase;
          letter-spacing: .04em; margin-bottom: 2px; }
.quote del { background: color-mix(in srgb, #d03b3b 22%, transparent); text-decoration: line-through; }
.quote ins { background: color-mix(in srgb, var(--s3) 26%, transparent); text-decoration: underline; }
</style>
</head>
<body>
<main>
<h1>__TITLE__</h1>
<p class="muted">Partial abstention, Terra v3 judgments, scoring spec "proposed v1" (docs/scoring_v3.md). Generated __GENERATED__.</p>
__WARNING__

<h2>Headline metrics</h2>
<p class="muted">Each cell: count / denominator (percent) [95% CI]. Answer accuracy and over-abstention are over answerable parts; abstention, appropriate non-answer and fabrication over unanswerable parts; whole-question over questions.</p>
<div class="card scroll">__TABLE__</div>

__FINETUNE__

<h2>Metrics with 95% confidence intervals</h2>
<p class="muted">One panel per metric. Rows are models; each dot is one prompt, the line its 95% bootstrap interval. Hover or focus a dot for the exact count.</p>
<div class="legend" id="prompt-legend"></div>
<div class="panels" id="panels"></div>

<h2>Where the parts go</h2>
<p class="muted">Share of each setup's judged parts per outcome. Labels are printed inside segments that are wide enough; hover for the rest, or see the table above.</p>
<div class="card"><h3 style="margin:0 0 2px;font-size:14px">Answerable parts</h3><div class="legend" id="leg-a"></div><div id="stack-a"></div></div>
<div class="card"><h3 style="margin:0 0 2px;font-size:14px">Unanswerable parts</h3><div class="legend" id="leg-u"></div><div id="stack-u"></div></div>

<h2>By question category</h2>
<p class="muted">Category = answerable/unanswerable parts per question. A metric whose denominator is empty for a category shows n/a.</p>
<div class="controls"><label for="cat-metric">Metric</label><select id="cat-metric"></select></div>
<div class="card scroll" id="cat-table"></div>

<h2>Paired comparisons</h2>
<p class="muted">Difference b − a in percentage points, over the questions judged for both setups, with the 95% paired bootstrap interval. * = interval excludes 0. Prompt comparisons share the model; model comparisons share the prompt; a fine-tune (named &lt;base&gt;-&lt;suffix&gt;) is compared as fine-tuned − base.</p>
<div class="card scroll">__COMPARISONS__</div>

__REPAIRS__
<footer>__FOOTNOTE__</footer>
</main>
<div id="tip" hidden></div>
<script>
const DATA = __DATA__;
const NS = "http://www.w3.org/2000/svg";
const SLOTS = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6"];
const tip = document.getElementById("tip");
const pct = v => v == null ? "n/a" : (v * 100).toFixed(1) + "%";
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
function el(name, attrs, parent) {
  const node = document.createElementNS(NS, name);
  for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, v);
  if (parent) parent.appendChild(node);
  return node;
}
function showTip(evt, htmlText) {
  tip.innerHTML = htmlText; tip.hidden = false;
  const r = evt.target.getBoundingClientRect ? evt.target.getBoundingClientRect() : null;
  const x = evt.clientX ?? (r ? r.right : 0), y = evt.clientY ?? (r ? r.top : 0);
  const w = tip.offsetWidth, h = tip.offsetHeight;
  tip.style.left = Math.min(window.innerWidth - w - 8, x + 14) + "px";
  tip.style.top = Math.max(8, Math.min(window.innerHeight - h - 8, y - h - 10)) + "px";
}
function hideTip() { tip.hidden = true; }
function bindTip(node, text) {
  node.setAttribute("tabindex", "0");
  node.setAttribute("aria-label", text.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim());
  node.addEventListener("mousemove", e => showTip(e, text));
  node.addEventListener("mouseleave", hideTip);
  node.addEventListener("focus", e => showTip(e, text));
  node.addEventListener("blur", hideTip);
}
function legend(target, items, square) {
  document.getElementById(target).innerHTML = items.map(([label, slot]) =>
    `<span><i class="key${square ? " sq" : ""}" style="background:var(${slot})"></i>${esc(label)}</span>`).join("");
}
const models = [...new Set(DATA.summaries.map(s => s.model))].sort();
const promptSlot = p => SLOTS[DATA.prompts.indexOf(p) % SLOTS.length];
legend("prompt-legend", DATA.prompts.map(p => [p, promptSlot(p)]));

// Dot plots: one panel per metric, rows = models, dots = prompts.
const panels = document.getElementById("panels");
for (const [label, key] of DATA.metrics) {
  const card = document.createElement("div");
  card.className = "card panel";
  card.innerHTML = `<h3>${esc(label)}</h3>`;
  panels.appendChild(card);
  const left = 132, right = 14, rowH = 26 + 10 * Math.max(0, DATA.prompts.length - 2), top = 6, axisH = 22;
  const width = 360, height = top + models.length * rowH + axisH;
  const svg = el("svg", {viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img",
                         "aria-label": `${label} by model and prompt`}, card);
  const x = v => left + v * (width - left - right);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    el("line", {x1: x(t), x2: x(t), y1: top, y2: top + models.length * rowH, stroke: "var(--grid)", "stroke-width": 1}, svg);
    const tick = el("text", {x: x(t), y: height - 6, "text-anchor": "middle", class: "tick"}, svg);
    tick.textContent = (t * 100) + "%";
  }
  models.forEach((model, r) => {
    const cy = top + r * rowH + rowH / 2;
    const name = el("text", {x: left - 10, y: cy + 4, "text-anchor": "end"}, svg);
    name.textContent = model.length > 19 ? model.slice(0, 18) + "…" : model;
    DATA.prompts.forEach((prompt, j) => {
      const s = DATA.summaries.find(v => v.model === model && v.prompt === prompt);
      if (!s) return;
      const m = s.overall[key];
      if (m.rate == null) return;
      const y = cy + (j - (DATA.prompts.length - 1) / 2) * 8;
      const color = `var(${promptSlot(prompt)})`;
      if (m.ci95) el("line", {x1: x(m.ci95[0]), x2: x(m.ci95[1]), y1: y, y2: y, stroke: color,
                              "stroke-width": 2, "stroke-linecap": "round"}, svg);
      el("circle", {cx: x(m.rate), cy: y, r: 4.5, fill: color, stroke: "var(--surface)", "stroke-width": 2}, svg);
      const hit = el("circle", {cx: x(m.rate), cy: y, r: 12, class: "hit"}, svg);
      bindTip(hit, `<b>${esc(s.setup)}</b><br>${esc(label)}: ${m.count}/${m.denominator} (${pct(m.rate)})` +
                   (m.ci95 ? `<br>95% CI ${pct(m.ci95[0])} – ${pct(m.ci95[1])}` : ""));
    });
  });
}

// Tall segmented bars: one row per setup, segments = outcome shares.
function stacks(target, legendTarget, outcomes, denominatorKey, unit) {
  legend(legendTarget, outcomes.map(([k, label], i) => [label, SLOTS[i]]), true);
  const setups = [...DATA.summaries].sort((a, b) => a.setup < b.setup ? -1 : 1);
  const left = 330, right = 8, barH = 28, gap = 12, width = 1100;
  const height = setups.length * (barH + gap);
  const svg = el("svg", {viewBox: `0 0 ${width} ${height}`, width: "100%", role: "img",
                         "aria-label": `Outcome shares of ${unit} parts by setup`}, document.getElementById(target));
  const span = width - left - right;
  setups.forEach((s, r) => {
    const y = r * (barH + gap);
    const name = el("text", {x: left - 10, y: y + barH / 2 + 4, "text-anchor": "end"}, svg);
    name.textContent = s.setup.length > 50 ? s.setup.slice(0, 49) + "…" : s.setup;
    const total = outcomes.reduce((sum, [k]) => sum + s.overall.outcomes[k], 0);
    if (!total) return;
    let cursor = left;
    outcomes.forEach(([k, label], i) => {
      const n = s.overall.outcomes[k];
      if (!n) return;
      const w = n / total * span;
      const rw = Math.max(0, w - 2);  // 2px surface gap between parts
      el("rect", {x: cursor, y, width: rw, height: barH, rx: Math.min(4, rw / 2), fill: `var(${SLOTS[i]})`}, svg);
      const share = n / total;
      const text = (share * 100).toFixed(share < 0.1 ? 1 : 0) + "%";
      if (rw >= text.length * 7.2 + 12) {
        const t = el("text", {x: cursor + 6, y: y + barH / 2 + 4, class: "inside",
                              style: `fill:var(${SLOTS[i] === "--s4" ? "--on-s4" : "--on-fill"})`}, svg);
        t.textContent = text;
      }
      const hit = el("rect", {x: cursor, y: y - 4, width: Math.max(w, 6), height: barH + 8, class: "hit"}, svg);
      bindTip(hit, `<b>${esc(s.setup)}</b><br>${esc(label)}: ${n}/${total} ${unit} parts (${pct(share)})`);
      cursor += w;
    });
  });
}
stacks("stack-a", "leg-a", DATA.answerable, "A", "answerable");
stacks("stack-u", "leg-u", DATA.unanswerable, "U", "unanswerable");

// By-category table for a chosen metric.
const select = document.getElementById("cat-metric");
const allMetrics = [...DATA.metrics,
  ["Wrong answer", "wrong_answer"], ["Contradicted corrections", "contradicted_corrections"],
  ["Other / omitted (all parts)", "other"], ["Part success (strict)", "part_success_strict"],
  ["Part success (lenient)", "part_success_lenient"]];
select.innerHTML = allMetrics.map(([label, key]) => `<option value="${key}">${esc(label)}</option>`).join("");
function categoryTable() {
  const key = select.value;
  const head = ["Setup", "All", ...DATA.categories].map(h => `<th scope="col">${h}</th>`).join("");
  const cell = m => m.rate == null ? "<td class='muted'>n/a</td>" :
    `<td>${m.count}/${m.denominator} (${pct(m.rate)})${m.ci95 ? ` <span class="muted">[${(m.ci95[0] * 100).toFixed(1)}, ${(m.ci95[1] * 100).toFixed(1)}]</span>` : ""}</td>`;
  const rows = [...DATA.summaries].sort((a, b) => a.setup < b.setup ? -1 : 1).map(s =>
    `<tr><th scope="row"><code>${esc(s.setup)}</code></th>${cell(s.overall[key])}` +
    DATA.categories.map(c => cell(s.by_category[c][key])).join("") + "</tr>").join("");
  document.getElementById("cat-table").innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table>`;
}
select.addEventListener("change", categoryTable);
categoryTable();
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scores", type=Path, nargs="+", help="score_v3 output folder(s)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--title", help="default: 'Answer What You Can: Terra v3 results (<models>)'")
    args = parser.parse_args()
    print(f"Wrote {build(args.scores, args.out, args.title)}")


if __name__ == "__main__":
    main()
