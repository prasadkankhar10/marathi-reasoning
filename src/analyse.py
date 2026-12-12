"""Score all raw outputs, measure thinking language, run stats, and build charts.

Outputs:
- outputs/all_scored.csv
- report/figures/accuracy_by_condition.png
- report/figures/language_mix_by_condition.png
- report/figures/token_length_by_condition.png

Usage:
    python src/analyse.py
    python src/analyse.py --no-melid   # quick check without loading MeLID model
"""

import argparse
import glob
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

from langid import dominant, load_melid_labeller, profile
from score import gold_number, score

CONDITION_ORDER = ["E-free", "D-free", "D-en", "D-mr", "R-free", "R-en", "R-mr"]
LANG_ORDER = ["english", "marathi", "hindi", "roman_marathi", "mixed"]

COMPARISONS = [
    ("E-free", "D-free"),  # H1: English vs Marathi question
    ("D-free", "R-free"),  # script effect
    ("D-en", "D-mr"),      # H3: forced English vs forced Marathi (Devanagari)
    ("R-en", "R-mr"),      # H3: forced English vs forced Marathi (Roman)
]


def load_and_score(problems_path, outputs_dir, latin_labeller=None):
    """Score every JSONL file under outputs/*/*.jsonl and return a DataFrame."""
    with open(problems_path, encoding="utf-8") as f:
        problems = {p["id"]: p for p in (json.loads(line) for line in f if line.strip())}

    rows = []
    pattern = os.path.join(outputs_dir, "*", "*.jsonl")
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                o = json.loads(line)
                gold = gold_number(problems[o["id"]]["gold"])
                s = score(o["text"], gold, o["finish_reason"])
                lang = profile(s["thinking"], latin_labeller)
                rows.append({**o, **s, **lang, "dominant": dominant(lang)})

    if not rows:
        raise FileNotFoundError(f"No output JSONL rows found under {pattern}")

    df = pd.DataFrame(rows).drop(columns=["text", "thinking"])
    return df


def accuracy_table(df):
    """Per-model, per-condition accuracy with Wilson 95% confidence intervals."""
    t = (
        df.groupby(["model", "condition"])
        .agg(
            n=("correct", "size"),
            n_correct=("correct", "sum"),
            truncated=("truncated", "mean"),
            median_tokens=("n_tokens", "median"),
        )
        .reset_index()
    )
    t["accuracy"] = t["n_correct"] / t["n"]
    t["ci_low"], t["ci_high"] = proportion_confint(
        t["n_correct"], t["n"], method="wilson"
    )
    return t


def paired_test(df, model, cond_a, cond_b):
    """McNemar's exact test: same problems, two conditions."""
    sub = df[df["model"] == model]
    a = sub[sub["condition"] == cond_a].set_index("id")["correct"].astype(bool)
    b = sub[sub["condition"] == cond_b].set_index("id")["correct"].astype(bool)
    a, b = a.align(b, join="inner")
    table = [
        [(a & b).sum(), (a & ~b).sum()],
        [(~a & b).sum(), (~a & ~b).sum()],
    ]
    return {
        "model": model,
        "a": cond_a,
        "b": cond_b,
        "acc_a": round(float(a.mean()), 4),
        "acc_b": round(float(b.mean()), 4),
        "p_value": float(mcnemar(table, exact=True).pvalue),
    }


def make_charts(df, acc_df, figures_dir):
    """Create the 3 required charts."""
    os.makedirs(figures_dir, exist_ok=True)
    models = sorted(acc_df["model"].unique())
    conds = [c for c in CONDITION_ORDER if c in acc_df["condition"].unique()]

    # 1. Accuracy by condition with 95% Wilson CIs, models side by side
    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.38 if len(models) > 1 else 0.55
    x_base = range(len(conds))

    for idx, model in enumerate(models):
        sub = acc_df[acc_df["model"] == model].set_index("condition").reindex(conds)
        offset = (idx - (len(models) - 1) / 2) * width
        xs = [x + offset for x in x_base]
        y = sub["accuracy"].values
        err_low = y - sub["ci_low"].values
        err_high = sub["ci_high"].values - y
        ax.bar(xs, y, width=width, label=model, alpha=0.9)
        ax.errorbar(xs, y, yerr=[err_low, err_high], fmt="none", ecolor="black", capsize=4)

    ax.set_xticks(list(x_base))
    ax.set_xticklabels(conds)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy (Wilson 95% CI)")
    ax.set_title("GSM8K-Indic Accuracy by Condition")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "accuracy_by_condition.png"), dpi=200)
    plt.close(fig)

    # 2. Dominant thinking language mix per condition (stacked bars)
    fig, axes = plt.subplots(
        1, len(models), figsize=(6 * len(models), 4.8), sharey=True, squeeze=False
    )
    for ax, model in zip(axes[0], models):
        sub = df[df["model"] == model]
        ct = pd.crosstab(sub["condition"], sub["dominant"], normalize="index")
        ct = ct.reindex(index=conds, columns=LANG_ORDER, fill_value=0.0)
        ct.plot(kind="bar", stacked=True, ax=ax, width=0.7)
        ax.set_title(f"Thinking Language — {model}")
        ax.set_xlabel("Condition")
        ax.set_ylabel("Share of traces")
        ax.set_xticklabels(conds, rotation=0)
        ax.set_ylim(0, 1.0)
        ax.legend(title="Language", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "language_mix_by_condition.png"), dpi=200)
    plt.close(fig)

    # 3. Output / thinking token length box plots
    fig, axes = plt.subplots(
        1, len(models), figsize=(6 * len(models), 4.8), sharey=True, squeeze=False
    )
    for ax, model in zip(axes[0], models):
        sub = df[df["model"] == model]
        data = [sub[sub["condition"] == c]["n_tokens"].values for c in conds]
        ax.boxplot(data, tick_labels=conds, showfliers=False)
        ax.set_title(f"Thinking Length — {model}")
        ax.set_xlabel("Condition")
        ax.set_ylabel("Tokens")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(figures_dir, "token_length_by_condition.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Score outputs, run tests, make charts.")
    parser.add_argument("--problems", default="data/problems_300.jsonl")
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--figures-dir", default="report/figures")
    parser.add_argument("--no-melid", action="store_true", help="Skip loading MeLID model")
    parser.add_argument("--device", type=int, default=0, help="Device index for MeLID (-1 for CPU)")
    args = parser.parse_args()

    labeller = None if args.no_melid else load_melid_labeller(device=args.device)
    df = load_and_score(args.problems, args.outputs_dir, latin_labeller=labeller)

    out_csv = os.path.join(args.outputs_dir, "all_scored.csv")
    df.to_csv(out_csv, index=False)
    print(f"Saved {out_csv} ({len(df)} rows)")

    acc = accuracy_table(df)
    print("\n=== Accuracy Table (Wilson 95% CI) ===")
    print(acc.to_string(index=False))

    models = sorted(df["model"].unique())
    tests = [
        paired_test(df, m, a, b)
        for m in models
        for a, b in COMPARISONS
        if {a, b}.issubset(set(df[df["model"] == m]["condition"]))
    ]
    alpha = 0.05 / len(tests) if tests else 0.05
    if tests:
        tests_df = pd.DataFrame(tests)
        tests_df["sig_bonferroni"] = tests_df["p_value"] < alpha
        print(f"\n=== Paired McNemar Tests (Bonferroni alpha = {alpha:.4f}) ===")
        print(tests_df.to_string(index=False))

    make_charts(df, acc, args.figures_dir)
    print(f"\nSaved charts to {args.figures_dir}/")


if __name__ == "__main__":
    main()
