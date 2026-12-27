"""Compare single models and ensembles from the saved logits. No GPU needed."""
import argparse
import csv
import json
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (0, 1, 2)
# Folder ending per model. After the learning-rate check this can become e.g. "_lr3e-04".
MODELS = {"resnet50": "_lr3e-04", "swin_t": "_lr3e-04", "maxvit_t": "_lr3e-04"}


def load(model, seed):
    folder = ROOT / "results" / f"{model}_s{seed}{MODELS[model]}"
    data = np.load(folder / "logits.npz")
    probs = {}
    for split in ("val", "test"):
        z = data[f"{split}_logits"].astype(np.float64)
        z = np.exp(z - z.max(axis=1, keepdims=True))
        probs[split] = z / z.sum(axis=1, keepdims=True)
    labels = {split: data[f"{split}_labels"] for split in ("val", "test")}
    params = json.loads((folder / "config.json").read_text())["params"] / 1e6
    return probs, labels, params


def best_weight(p_a, p_b, y):
    """Weight of model A with the best validation accuracy (ties: closest to 0.5)."""
    grid = np.linspace(0, 1, 21)
    acc = [((w * p_a + (1 - w) * p_b).argmax(1) == y).mean() for w in grid]
    return max(zip(acc, -np.abs(grid - 0.5), grid))[2]


def save(name, rows):
    folder = ROOT / "results/tables"
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    widths = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in rows[0]}
    print(f"\n== {name} ==")
    print("  ".join(k.ljust(w) for k, w in widths.items()))
    for r in rows:
        print("  ".join(str(r[k]).ljust(w) for k, w in widths.items()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("val", "test"), default="val")
    split = p.parse_args().split

    probs, params, y = {}, {}, None
    for m in MODELS:
        for s in SEEDS:
            probs[m, s], labels, params[m] = load(m, s)
            assert y is None or all((labels[k] == y[k]).all() for k in y), "Label order differs"
            y = labels
    target = y[split]

    # Every system gets 3 predictions, one per seed (or seed pair)
    preds, size = {}, {}
    for m in MODELS:
        preds[m] = [probs[m, s][split].argmax(1) for s in SEEDS]
        size[m] = params[m]

    diversity = []
    for a, b in combinations_with_replacement(MODELS, 2):
        # Same model twice: use different seeds. Different models: use the same seed.
        pairs = [(s, (s + 1) % 3 if a == b else s) for s in SEEDS]
        soft, weighted, weights, stats = [], [], [], []
        for i, j in pairs:
            pa, pb = probs[a, i], probs[b, j]
            soft.append(((pa[split] + pb[split]) / 2).argmax(1))
            if a != b:
                w = best_weight(pa["val"], pb["val"], y["val"])
                weights.append(w)
                weighted.append((w * pa[split] + (1 - w) * pb[split]).argmax(1))
            ya, yb = pa[split].argmax(1), pb[split].argmax(1)
            wrong_a, wrong_b = ya != target, yb != target
            stats.append([(ya != yb).mean(), np.corrcoef(wrong_a, wrong_b)[0, 1],
                          (wrong_a & wrong_b).mean(), 1 - (wrong_a & wrong_b).mean()])
        name = f"{a} + {b}"
        preds[f"{name} (soft)"], size[f"{name} (soft)"] = soft, params[a] + params[b]
        if weighted:
            preds[f"{name} (weighted)"] = weighted
            size[f"{name} (weighted)"] = params[a] + params[b]
            print(f"Weight of {a} in {name}, per seed:", [round(float(w), 2) for w in weights])
        d = np.mean(stats, axis=0)
        diversity.append({"pair": name, "disagree_%": f"{100 * d[0]:.1f}",
                          "error_correlation": f"{d[1]:.3f}", "both_wrong_%": f"{100 * d[2]:.1f}",
                          "one_correct_%": f"{100 * d[3]:.1f}"})

    preds["all three (soft)"] = [sum(probs[m, s][split] for m in MODELS).argmax(1) for s in SEEDS]
    size["all three (soft)"] = sum(params.values())

    rows = []
    for name, runs in preds.items():
        acc = 100 * np.array([(r == target).mean() for r in runs])
        f1 = 100 * np.array([f1_score(target, r, average="macro") for r in runs])
        rows.append({"system": name, "params_M": f"{size[name]:.1f}",
                     "accuracy": f"{acc.mean():.2f} ± {acc.std(ddof=1):.2f}",
                     "macro_F1": f"{f1.mean():.2f} ± {f1.std(ddof=1):.2f}"})
    save(f"{split}_results", rows)
    save(f"{split}_diversity", diversity)

    # Is the difference larger than chance? Bootstrap over the images.
    mixed = "resnet50 + swin_t (soft)"
    questions = [
        (mixed, "swin_t"),                      # does the ensemble beat its best member?
        (mixed, "resnet50 + resnet50 (soft)"),  # does mixing beat two CNNs?
        (mixed, "swin_t + swin_t (soft)"),      # does mixing beat two Transformers?
        (mixed, "maxvit_t"),                    # ensemble or hybrid?
        ("maxvit_t", "swin_t"),                 # does the hybrid beat the Transformer?
        ("maxvit_t", "resnet50"),               # does the hybrid beat the CNN?
    ]
    correct = {n: np.mean([r == target for r in runs], axis=0) for n, runs in preds.items()}
    draws = np.random.default_rng(0).integers(0, len(target), (2000, len(target)))
    rows = []
    for a, b in questions:
        diff = 100 * (correct[a] - correct[b])
        low, high = np.percentile(diff[draws].mean(axis=1), [2.5, 97.5])
        rows.append({"A": a, "B": b, "A_minus_B": f"{diff.mean():+.2f}",
                     "95%_interval": f"[{low:+.2f}, {high:+.2f}]",
                     "clear": "yes" if low > 0 or high < 0 else "no"})
    save(f"{split}_comparisons", rows)


if __name__ == "__main__":
    main()