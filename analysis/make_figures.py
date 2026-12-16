"""Build the report's figures (Figures 3-7) from the scored results.

The results are not part of this repository. --results points to a folder with this layout:

  test_scores/                 evaluation.score_v3 output for the 14 test setups (6 base models x 2
                               prompts, plus Qwen3-8B and Gemma 4 12B SFT): <setup>.summary.json,
                               <setup>.per_part.jsonl and comparisons.json
  qwen_dpo_val1000/sweep.csv   one row per Qwen3-8B on-policy DPO run on val-1000 (columns run, cohort,
                               strict_success, over_abstention, fabrication, ...; rates in %),
                               collected from the runs' score_v3 summaries
  qwen_luna_dpo_val600/        evaluation.score_v3 summaries of the Qwen3-8B off-policy (Luna-pair)
                               DPO checkpoints on val-600: <run>.summary.json
  gemma_dpo_val1000/           evaluation.score_v3 summaries of the Gemma 4 12B DPO runs on val-1000
  side_effects.json            general-benchmark scores (lm-evaluation-harness, see side_effects/)

Usage:
  python3 -m analysis.make_figures --results RESULTS_DIR --out figs/
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RESULTS = None  # set from --results in main()
SCORES = None

# Reference palette (dataviz skill), light mode, first three categorical slots.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, TEXT, TEXT2, GRID = "#8c8c8c", "#191919", "#666666", "#e5e5e5"

MODELS = [  # (setup prefix, label)
    ("qwen3-8b__recommended", "Qwen3-8B"),
    ("llama31-8b__recommended", "Llama-3.1-8B"),
    ("gemma4-12b__recommended", "Gemma 4 12B"),
    ("gemma4-31b__recommended", "Gemma 4 31B"),
    ("gpt-6-luna__codex-stripped", "GPT-6 Luna"),
    ("claude-haiku-5-5__cli-stripped", "Claude Haiku 5.5"),
]
CATS = ["3A0U", "2A1U", "1A2U", "0A3U"]
CAT_LABELS = ["3A/0U", "2A/1U", "1A/2U", "0A/3U"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def summary(setup):
    return json.loads((SCORES / f"{setup}.summary.json").read_text())


def pct(entry):
    return 100 * entry["rate"]


def comparisons():
    return json.loads((SCORES / "comparisons.json").read_text())["comparisons"]


def find_cmp(a, b):
    for c in comparisons():
        if c["a"] == a and c["b"] == b:
            return c
    raise KeyError((a, b))


def grid(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_prompt_effects(out):
    """Paired change (abstention prompt - naive prompt) with 95% CI, per model."""
    metrics = [("question_success_strict", "Strict success"),
               ("fabrication", "Unsupported answers"),
               ("answer_accuracy", "Answer accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 1.9), sharey=True)
    ys = list(range(len(MODELS)))[::-1]
    for ax, (key, title) in zip(axes, metrics):
        for y, (prefix, _) in zip(ys, MODELS):
            m = find_cmp(f"{prefix}__naive", f"{prefix}__abstention")["metrics"][key]
            d, (lo, hi) = 100 * m["difference"], [100 * v for v in m["ci95"]]
            ax.plot([lo, hi], [y, y], color=BLUE, linewidth=2, solid_capstyle="round")
            ax.plot(d, y, "o", color=BLUE, markersize=4.5, markeredgecolor="white", markeredgewidth=0.8)
        ax.axvline(0, color=TEXT2, linewidth=0.6)
        ax.set_title(title, fontsize=8, color=TEXT)
        ax.set_xlabel("Change (pp)")
        grid(ax)
    axes[0].set_yticks(ys)
    axes[0].set_yticklabels([label for _, label in MODELS])
    axes[0].tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(out / "prompt_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_categories(out):
    """Strict whole-question success by answerability class: base naive, base abstention, SFT naive."""
    panels = [("Qwen3-8B", "qwen3-8b"), ("Gemma 4 12B", "gemma4-12b")]
    sft = {"qwen3-8b": "qwen3-8b-sft__recommended__naive", "gemma4-12b": "gemma4-12b-lora-sft__recommended__naive"}
    series = [("Base, naive prompt", lambda m: f"{m}__recommended__naive", GRAY),
              ("Base, abstention prompt", lambda m: f"{m}__recommended__abstention", BLUE),
              ("LoRA SFT, naive prompt", lambda m: sft[m], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True)
    width = 0.26
    for ax, (title, model) in zip(axes, panels):
        for k, (label, name, color) in enumerate(series):
            s = summary(name(model))
            vals = [pct(s["by_category"][c]["question_success_strict"]) for c in CATS]
            xs = [i + (k - 1) * (width + 0.02) for i in range(len(CATS))]
            ax.bar(xs, vals, width=width, color=color, label=label, edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(len(CATS)))
        ax.set_xticklabels(CAT_LABELS)
        ax.set_title(title, fontsize=8, color=TEXT)
        ax.set_ylim(0, 100)
        grid(ax, "y")
    axes[0].set_ylabel("Strict success (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "category_strict.pdf", bbox_inches="tight")
    plt.close(fig)


def dpo_points():
    on = []
    with open(RESULTS / "qwen_dpo_val1000/sweep.csv") as f:
        for r in csv.DictReader(f):
            if r["cohort"] == "val1000":
                on.append((r["run"], float(r["fabrication"]), float(r["over_abstention"]), float(r["strict_success"])))
    off = []
    luna = RESULTS / "qwen_luna_dpo_val600"
    for name in ["sft", "3k-step25", "3k-step50", "3k-final", "A-step50", "A-step75", "A-step100", "A-final",
                 "B-step50", "B-step75", "B-step100", "B-final"]:
        o = json.loads((luna / f"{name}.summary.json").read_text())["overall"]
        off.append((name, pct(o["fabrication"]), pct(o["over_abstention"]), pct(o["question_success_strict"])))
    gemma = {}
    gdir = RESULTS / "gemma_dpo_val1000"
    for name in ["sft", "dpo-luna-b-ckpt25", "dpo-luna-b-ckpt50", "dpo-luna-b-ckpt75", "dpo-iter1t-iter1"]:
        o = json.loads((gdir / f"{name}.summary.json").read_text())["overall"]
        gemma[name] = (pct(o["fabrication"]), pct(o["over_abstention"]))
    return on, off, gemma


def fig_dpo(out):
    """Over-abstention vs fabrication on validation, each DPO run against SFT on its own cohort."""
    on, off, gemma = dpo_points()
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.4), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    axes[1].sharex(axes[0])
    axes[1].sharey(axes[0])
    dot = dict(markersize=5, markeredgecolor="white", markeredgewidth=0.8, linestyle="none", zorder=3)

    def sft_star(ax, fab, oa, offset=(5, 3)):
        ax.plot(fab, oa, marker="*", color=TEXT, markersize=10, linestyle="none", zorder=4, label="SFT")
        ax.annotate("SFT", (fab, oa), xytext=offset, textcoords="offset points", color=TEXT, fontsize=7)

    # On-policy: label text and offset (points) per run, placed by hand to avoid collisions.
    on_style = {"dpo1-2to1": ("2:1", (4, 3)), "iter1-mixed-1to1": ("1:1 mixed", (3, 4)),
                "iter1t-1to1": ("1:1", (-14, 3)), "iter1t-3to2-selected": ("3:2 (selected)", (-50, -10)),
                "iter2-3to2": ("3:2", (-4, 4)), "iter2-7to10-fresh": ("7:10", (5, -7)),
                "iter2-1to2": ("1:2", (5, -2))}
    ax = axes[0]
    for name, fab, oa, _ in on:
        if name == "sft":
            sft_star(ax, fab, oa, offset=(7, -3))
            continue
        selected = "selected" in name
        color = ORANGE if selected else AQUA if name.startswith("iter2") else BLUE
        ax.plot(fab, oa, "o", color=color, **{**dot, "zorder": 5 if selected else 3, "markersize": 6 if selected else 5})
        text, offset = on_style[name]
        ax.annotate(text, (fab, oa), xytext=offset, textcoords="offset points", color=TEXT2, fontsize=6)
    ax.plot([], [], "o", color=BLUE, label="Round 1 (from SFT)", **dot)
    ax.plot([], [], "o", color=AQUA, label="Round 2 (from 3:2)", **dot)
    ax.plot([], [], "o", color=ORANGE, label="Selected", **dot)
    ax.legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
    ax.set_title("Qwen3-8B on-policy (val-1000)", fontsize=8, color=TEXT)

    # Off-policy: one line per run through its checkpoints, labeled at the final checkpoint.
    ax = axes[1]
    pts = {name: (fab, oa) for name, fab, oa, _ in off}
    sft_star(ax, *pts["sft"])
    runs = [("3k", "3k pairs", BLUE, ["3k-step25", "3k-step50", "3k-final"]),
            ("A", "14k pairs (A)", ORANGE, ["A-step50", "A-step75", "A-step100", "A-final"]),
            ("B", "12k revised (B)", AQUA, ["B-step50", "B-step75", "B-step100", "B-final"])]
    for _, label, color, names in runs:
        xs, ys = zip(*[pts["sft"]] + [pts[n] for n in names])
        ax.plot(xs, ys, color=color, linewidth=1.2, alpha=0.8, zorder=2)
        ax.plot(xs[1:], ys[1:], "o", color=color, label=label, **dot)
    ax.legend(loc="upper right", fontsize=6.5, handletextpad=0.3)
    ax.set_title("Qwen3-8B off-policy (val-600)", fontsize=8, color=TEXT)

    # Gemma: the on-policy round-1 run and the off-policy run-B checkpoints.
    ax = axes[2]
    sft_star(ax, *gemma["sft"], offset=(-15, 5))
    names = ["dpo-luna-b-ckpt25", "dpo-luna-b-ckpt50", "dpo-luna-b-ckpt75"]
    xs, ys = zip(*[gemma["sft"]] + [gemma[n] for n in names])
    ax.plot(xs, ys, color=AQUA, linewidth=1.2, alpha=0.8, zorder=2)
    ax.plot(xs[1:], ys[1:], "o", color=AQUA, label="Luna pairs (B)", **dot)
    for n, step, off_ in zip(names, ["25", "50", "75"], [(5, 2), (-12, -10), (-14, 5)]):
        ax.annotate(f"step {step}", gemma[n], xytext=off_, textcoords="offset points", color=TEXT2, fontsize=6)
    ax.plot(*gemma["dpo-iter1t-iter1"], "o", color=ORANGE, label="On-policy 3:2", **{**dot, "zorder": 5, "markersize": 6})
    ax.annotate("3:2", gemma["dpo-iter1t-iter1"], xytext=(6, -2), textcoords="offset points", color=TEXT2, fontsize=6)
    ax.set_xlim(6, 14.5)
    ax.set_ylim(3, 9.5)
    ax.legend(loc="upper left", fontsize=6.5, handletextpad=0.3)
    ax.set_title("Gemma 4 12B (val-1000, zoomed)", fontsize=8, color=TEXT)

    for ax in axes:
        ax.set_xlabel("Unsupported answers (%)")
        grid(ax, "both")
    axes[0].set_ylabel("Over-abstention (%)")
    axes[1].tick_params(labelleft=False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "dpo_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_side_effects(out):
    """General benchmarks without a passage: base vs SFT vs DPO, one panel per model."""
    data = json.loads((RESULTS / "side_effects.json").read_text())["benchmarks"]
    tasks = ["IFEval", "GSM8K", "TriviaQA", "NQ-open"]
    series = [("Base", GRAY), ("SFT", ORANGE), ("DPO", AQUA)]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.0), sharey=True)
    width = 0.26
    for ax, (key, title) in zip(axes, [("qwen3-8b", "Qwen3-8B"), ("gemma4-12b", "Gemma 4 12B")]):
        for i, (label, color) in enumerate(series):
            xs = [t + (i - 1) * width for t in range(len(tasks))]
            vals = [data[key][t][i] for t in tasks]
            ax.bar(xs, vals, width=width - 0.03, color=color, label=label, zorder=3)
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:.0f}", (x, v), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=5.5, color=TEXT2)
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks)
        ax.set_ylim(0, 100)
        ax.set_title(title, fontsize=8, color=TEXT)
        grid(ax, "y")
    axes[0].set_ylabel("Score (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=1.5)
    fig.savefig(out / "side_effects.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_fabrication_by_class(out):
    """Unsupported-answer rate on unanswerable parts by question class, base models, naive prompt."""
    classes = [("2A1U", "2A/1U", "#9ec5f2"), ("1A2U", "1A/2U", "#4a8fe0"), ("0A3U", "0A/3U", "#1d4f8f")]
    rates = {}
    for prefix, label in MODELS:
        n, k = {c: 0 for c, _, _ in classes}, {c: 0 for c, _, _ in classes}
        with open(SCORES / f"{prefix}__naive.per_part.jsonl") as fh:
            for line in fh:
                p = json.loads(line)
                if p["answerable"]:
                    continue
                n[p["category"]] += 1
                k[p["category"]] += p["outcome"] == "fabrication"
        rates[label] = [100 * k[c] / n[c] for c, _, _ in classes]
    fig, ax = plt.subplots(figsize=(3.1, 2.0))
    width = 0.26
    labels = [label for _, label in MODELS]
    for i, (_, name, color) in enumerate(classes):
        xs = [m + (i - 1) * width for m in range(len(labels))]
        ax.bar(xs, [rates[l][i] for l in labels], width=width - 0.03, color=color, label=name, zorder=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(["Qwen3\n8B", "Llama\n3.1 8B", "Gemma\n12B", "Gemma\n31B", "GPT-6\nLuna", "Haiku\n5.5"], fontsize=6)
    ax.set_ylabel("Unsupported answers (%)")
    ax.legend(title="Question class", fontsize=6.5, title_fontsize=6.5, loc="upper right")
    grid(ax, "y")
    fig.tight_layout()
    fig.savefig(out / "fabrication_by_class.pdf", bbox_inches="tight")
    plt.close(fig)
    return rates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True, help="Folder with the scored results (see above)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    global RESULTS, SCORES
    RESULTS, SCORES = args.results, args.results / "test_scores"
    args.out.mkdir(parents=True, exist_ok=True)
    fig_prompt_effects(args.out)
    fig_categories(args.out)
    fig_dpo(args.out)
    fig_side_effects(args.out)
    fig_fabrication_by_class(args.out)
    print("wrote", sorted(x.name for x in args.out.glob("*.pdf")))


if __name__ == "__main__":
    main()
