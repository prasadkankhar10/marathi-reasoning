"""Build data/problems_300.jsonl from sarvamai/gsm8k-indic (test split).

Aligns the Devanagari (`mr`) and Roman-script (`mr_roman`) subsets on the
`original_question` English string (NOT on row index), then samples 300
aligned problems with a fixed seed (42).
"""

import argparse
import json
import os
import random


def main():
    parser = argparse.ArgumentParser(description="Build 300 aligned GSM8K-Indic problems.")
    parser.add_argument("--out", default="data/problems_300.jsonl")
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    mr = load_dataset("sarvamai/gsm8k-indic", "mr", split="test")          # Devanagari
    mrr = load_dataset("sarvamai/gsm8k-indic", "mr_roman", split="test")   # Roman script

    print(f"Loaded mr={len(mr)} rows, mr_roman={len(mrr)} rows")
    print("Sample mr[0]:", mr[0])

    # Match the two subsets on the English question, NOT on row number.
    roman_by_en = {row["original_question"]: row["question"] for row in mrr}
    rows = []
    for row in mr:
        en = row["original_question"]
        if en in roman_by_en:
            rows.append(
                {
                    "en": en,
                    "mr_deva": row["question"],
                    "mr_roman": roman_by_en[en],
                    "gold": row["answer"],
                }
            )
    print(f"{len(rows)} problems have all three versions")

    random.seed(args.seed)  # fixed seed so anyone gets the same 300
    sample = random.sample(rows, args.n)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, r in enumerate(sample):
            r["id"] = i
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(sample)} problems to {args.out}")


if __name__ == "__main__":
    main()
