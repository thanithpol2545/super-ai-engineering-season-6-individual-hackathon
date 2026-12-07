# -*- coding: utf-8 -*-
"""
Self-evaluation: compare predictions on train.csv against gold answers using
the (approximate) grader normalization. Prints exact-match accuracy and dumps
the mismatches so you can inspect prompt/model failure modes.

Usage:
    python run.py --split train --out train_pred.csv
    python eval_train.py --pred train_pred.csv --gold ../train.csv
"""
import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize  # noqa: E402


def read(path, key="answer"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row[key] for row in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default="train_pred.csv")
    ap.add_argument("--gold", default="../train.csv")
    ap.add_argument("--miss-out", default="mismatches.csv")
    args = ap.parse_args()

    pred = read(args.pred)
    gold = read(args.gold)

    n = correct = 0
    misses = []
    for rid, g in gold.items():
        p = pred.get(rid, "")
        n += 1
        if normalize(p) == normalize(g):
            correct += 1
        else:
            misses.append((rid, g, p, normalize(g), normalize(p)))

    acc = correct / n if n else 0.0
    print(f"Exact-match accuracy (self-eval): {correct}/{n} = {acc:.4f}")

    with open(args.miss_out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "gold", "pred", "gold_norm", "pred_norm"])
        w.writerows(misses)
    print(f"Wrote {len(misses)} mismatches -> {args.miss_out}")


if __name__ == "__main__":
    main()
