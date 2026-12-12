"""Compare hand labels in data/langid_hand_labels_30.csv against src/langid.py.

Usage (Kaggle GPU recommended so MeLID runs fast):
    python src/check_langid.py --device 0
    python src/check_langid.py --no-melid   # quick check without MeLID
"""

import argparse
import csv
import json
import os

from langid import dominant, load_melid_labeller, profile
from score import split_output


def main():
    parser = argparse.ArgumentParser(description="Validate src/langid.py against hand labels.")
    parser.add_argument("--csv", default="data/langid_hand_labels_30.csv")
    parser.add_argument("--outputs-dir", default="outputs/qwen3-4b")
    parser.add_argument("--no-melid", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()

    labeller = None if args.no_melid else load_melid_labeller(device=args.device)

    # Load full thinking traces indexed by (condition, id)
    traces = {}
    for fname in os.listdir(args.outputs_dir):
        if not fname.endswith(".jsonl"):
            continue
        cond = fname[:-6]
        with open(os.path.join(args.outputs_dir, fname), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    o = json.loads(line)
                    thinking, _ = split_output(o["text"])
                    traces[(cond, int(o["id"]))] = thinking

    rows = []
    with open(args.csv, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            hand = row["hand_label"].strip().lower()
            if not hand:
                continue
            rows.append((row, hand))

    if not rows:
        print(f"No filled hand_label rows found in {args.csv}.")
        return

    agree = 0
    mismatches = []
    for row, hand in rows:
        cond = row["condition"]
        pid = int(row["id"])
        thinking = traces[(cond, pid)]
        p = profile(thinking, labeller)
        tool = dominant(p)
        ok = tool == hand
        if ok:
            agree += 1
        else:
            mismatches.append((cond, pid, hand, tool, p))

    total = len(rows)
    print(f"\nAgreement: {agree} / {total} ({agree / total * 100:.1f}%)")
    if agree >= 25 and total == 30:
        print("PASS: Meets the 25/30 target from Step 5!")
    elif total == 30:
        print("BELOW TARGET (25/30): Inspect mismatches below and adjust markers/threshold.")

    if mismatches:
        print("\n=== Mismatches ===")
        for cond, pid, hand, tool, p in mismatches:
            print(
                f"  {cond:6s} id={pid:2d} | hand={hand:13s} tool={tool:13s} | "
                f"deva={p['share_devanagari']:.2f} en={p['share_english']:.2f} "
                f"rmr={p['share_roman_marathi']:.2f} mr_m={p['marathi_markers']} hi_m={p['hindi_markers']}"
            )


if __name__ == "__main__":
    main()
