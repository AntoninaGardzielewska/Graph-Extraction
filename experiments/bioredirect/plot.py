"""Figures for the BioREDirect experiment, from results/*.json.

    uv run python experiments/bioredirect/plot.py
"""

import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"

# Reference categorical palette, fixed order: one hue per pipeline, everywhere.
COLORS = {"local": "#257de0", "local-relations": "#8fbbef", "plain": "#f47230", "hybrid": "#00b894", "baseline": "#9a9a9a"}
NAMES = {
    "local": "Local (GLiNER + GLiREL)",
    "local-relations": "Local, tuned for relations",
    "plain": "Haiku alone",
    "hybrid": "Hybrid (GLiNER + Haiku)",
    "baseline": "Co-occurrence baseline",
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
HAIKU_PRICE = (0.10, 0.50)  # $ per million input / output tokens

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.titleweight": "bold", "axes.titlesize": 11, "legend.frameon": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(name):
    return json.loads((RESULTS / name).read_text())


def bars(ax, groups, series, values, colors, labels=None, fmt="{:.2f}", width=0.8, fontsize=7.5):
    """Grouped bars with a 2px-ish gap between neighbours and value labels on top."""
    n = len(series)
    w = width / n
    x = np.arange(len(groups))
    for i, s in enumerate(series):
        v = values[i]
        pos = x - width / 2 + w * (i + 0.5)
        rects = ax.bar(pos, v, w * 0.92, color=colors[i], label=labels[i] if labels else s)
        for r, val in zip(rects, v):
            ax.annotate(fmt.format(val), (r.get_x() + r.get_width() / 2, r.get_height()),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=fontsize, color=INK2)
    ax.set_xticks(x, groups)
    ax.grid(axis="x", visible=False)


def history(studies):
    fig, axes = plt.subplots(1, len(studies), figsize=(4 * len(studies), 3.2), sharey=True)
    for ax, (name, t) in zip(axes, studies.items()):
        trials = t["trials"]
        x = [r["trial"] for r in trials]
        y = [r["graph_f1"] for r in trials]
        ax.scatter(x, y, s=22, color=COLORS[name], alpha=0.55, edgecolor="white", linewidth=1)
        ax.plot(x, np.maximum.accumulate(y), color=COLORS[name], linewidth=2, label="best so far")
        ax.set_title(NAMES[name], color=INK)
        ax.set_xlabel("trial")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    axes[0].set_ylabel("graph F1 (dev, 30 abstracts)")
    axes[0].legend(loc="lower right")
    fig.suptitle("Optuna search: every trial and the best so far", x=0.01, y=1.04, ha="left",
                 fontweight="bold")
    fig.savefig(FIGURES / "1-search-history.png")


def local_params(t):
    trials = t["trials"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    specs = [
        ("entities.threshold", "entity_f1", "GLiNER threshold", "typed entity F1"),
        ("extractor.threshold", "relation_f1", "GLiREL threshold (log)", "relation F1"),
        ("extractor.threshold", "relation_precision", "GLiREL threshold (log)", "relation precision"),
    ]
    for ax, (px, py, xl, yl) in zip(axes, specs):
        for neighbours, marker in ((True, "o"), (False, "^")):
            rows = [r for r in trials if r["extractor.neighbours_only"] is neighbours]
            ax.scatter([r[px] for r in rows], [r[py] for r in rows], s=34, marker=marker,
                       color=COLORS["local"], alpha=0.7 if neighbours else 0.35,
                       edgecolor="white", linewidth=1,
                       label="neighbours only" if neighbours else "all pairs")
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        if "extractor" in px:
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks([0.03, 0.1, 0.3, 0.6], ["0.03", "0.1", "0.3", "0.6"])
    axes[0].legend(loc="lower left")
    fig.suptitle("Local pipeline: what each setting does (one dot per trial)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "2-local-settings.png")


def best_per(trials, keys, metric):
    """Best metric for each combination of ``keys`` (the cleanup toggles are free, so
    the best over them is what that LLM setting can reach)."""
    out = {}
    for r in trials:
        k = tuple(r[key] for key in keys)
        out[k] = max(out.get(k, 0), r[metric])
    return out


def llm_params(plain, hybrid):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), gridspec_kw={"width_ratios": [3, 3, 2.2]})
    efforts = ["low", "medium", "high"]
    for ax, metric, title in ((axes[0], "entity_f1", "Typed entity F1"),
                              (axes[1], "relation_f1", "Relation F1")):
        p = best_per(plain["trials"], ["extractor.llm.effort"], metric)
        h = best_per(hybrid["trials"], ["extractor.llm.effort", "entities.threshold"], metric)
        series = [("Haiku alone", [p.get((e,), np.nan) for e in efforts], COLORS["plain"])]
        for th, alpha in ((0.3, "#00b894"), (0.5, "#00957a"), (0.7, "#006e5a")):
            series.append((f"Hybrid, GLiNER ≥ {th}", [h.get((e, th), np.nan) for e in efforts], alpha))
        bars(ax, efforts, [s[0] for s in series], [s[1] for s in series], [s[2] for s in series])
        ax.set_title(title, color=INK)
        ax.set_xlabel("Haiku effort")
    axes[0].legend(loc="upper left", fontsize=8, ncol=2, bbox_to_anchor=(0, -0.18))

    # What effort costs: Haiku's output (thinking included) and wait per call.
    ax = axes[2]
    usage = [json.loads(line) for line in (RESULTS / "usage.jsonl").read_text().splitlines()]
    out_tok = [np.mean([u["output"] for u in usage if u["effort"] == e]) for e in efforts]
    secs = [np.mean([u["seconds"] for u in usage if u["effort"] == e]) for e in efforts]
    rects = ax.bar(efforts, out_tok, 0.55, color="#7a7a7a")
    for r, t, sec in zip(rects, out_tok, secs):
        ax.annotate(f"{t:,.0f} tokens\n{sec:.1f} s", (r.get_x() + r.get_width() / 2, r.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7.5, color=INK2)
    ax.set_ylim(0, max(out_tok) * 1.3)
    ax.grid(axis="x", visible=False)
    ax.set_title("Output tokens per call", color=INK)
    ax.set_xlabel("Haiku effort")
    fig.suptitle("Haiku pipelines on dev: best F1 reached by each setting", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGURES / "3-haiku-settings.png")


def test_scores(test, base):
    runs = {r["name"]: r["exact"] for r in test["runs"]}
    runs["baseline"] = base["test"]
    order = ["local", "local-relations", "plain", "hybrid", "baseline"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
    for ax, field, title in ((axes[0], "entities_typed", "Typed entities"),
                             (axes[1], "relations", "Relations (labelled, directed)"),
                             (axes[2], "relations_unlabeled", "Relations (any label)")):
        names = [n for n in order if not (field == "entities_typed" and n == "baseline")]
        vals = [[runs[n][field][m] for m in ("precision", "recall", "f1")] for n in names]
        bars(ax, ["precision", "recall", "F1"], names, vals, [COLORS[n] for n in names],
             [NAMES[n] for n in names], fontsize=6.5)
        ax.set_title(title, color=INK)
        ax.set_ylim(0, 1)
    axes[1].legend(loc="upper center", fontsize=8, ncol=5, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle(f"Held-out test: {len(test['documents'])} BioREDirect abstracts, exact match",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    fig.savefig(FIGURES / "4-test-scores.png")


def per_label(test, field, fname, title, support_key="gold"):
    runs = {r["name"]: r["exact"][field]["labels"] for r in test["runs"]}
    order = ["local-relations", "plain", "hybrid"]
    gold = {}
    for lab, s in runs["plain"].items():
        gold[lab] = s["tp"] + s["fn"]
    labels = sorted([lab for lab in gold if gold[lab] > 0], key=lambda lab: gold[lab])
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(labels) + 1.2))
    y = np.arange(len(labels))
    h = 0.8 / len(order)
    for i, n in enumerate(order):
        vals = [runs[n].get(lab, {}).get("f1", 0) for lab in labels]
        ax.barh(y - 0.4 + h * (i + 0.5), vals, h * 0.9, color=COLORS[n], label=NAMES[n])
    ax.set_yticks(y, [f"{lab.replace('_', ' ').lower()}  (n={gold[lab]})" for lab in labels])
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 (test, exact)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(title, loc="left", color=INK)
    fig.savefig(FIGURES / fname)


def cost(test):
    usage = [json.loads(line) for line in (RESULTS / "usage.jsonl").read_text().splitlines()]
    tok_in = sum(u["input"] for u in usage)
    tok_out = sum(u["output"] for u in usage)
    low = [u for u in usage if u["effort"] == "low"]  # the effort both tuned Haiku configs use
    per_call = sum(u["input"] * HAIKU_PRICE[0] + u["output"] * HAIKU_PRICE[1] for u in low) / 1e6 / len(low)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for r in test["runs"]:
        n = r["name"]
        f1 = r["exact"]["relations"]["f1"]
        ax.scatter(r["seconds_per_doc"], f1, s=120, color=COLORS[n], edgecolor="white", linewidth=2,
                   zorder=3)
        dollars = "free" if n.startswith("local") else f"≈ ${per_call * 1000:.2f} / 1,000 abstracts"
        ax.annotate(f"{NAMES[n]}\n{dollars}", (r["seconds_per_doc"], f1), xytext=(8, -4),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xlabel("seconds per abstract (this laptop, sequential)")
    ax.set_ylabel("relation F1 (test)")
    ax.set_xlim(left=0)
    ax.set_ylim(0, max(r["exact"]["relations"]["f1"] for r in test["runs"]) * 1.4)
    ax.set_title("Quality against time and money", loc="left", color=INK)
    fig.savefig(FIGURES / "7-cost.png")
    return {"calls": len(usage), "input_tokens": tok_in, "output_tokens": tok_out,
            "dollars": (tok_in * HAIKU_PRICE[0] + tok_out * HAIKU_PRICE[1]) / 1e6,
            "dollars_per_call": per_call}


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    studies = {n: load(f"tune-{n}.json") for n in ("local", "plain", "hybrid")}
    history(studies)
    local_params(studies["local"])
    llm_params(studies["plain"], studies["hybrid"])
    test = load("test.json")
    test_scores(test, load("baseline.json"))
    per_label(test, "predicates", "5-predicates.png", "Relation F1 by predicate (test)")
    per_label(test, "entity_types", "6-entity-types.png", "Entity F1 by type (test)")
    print(json.dumps(cost(test), indent=1))
