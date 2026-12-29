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
MODELS = ("resnet50", "swin_t", "maxvit_t")
SUFFIX = "_lr3e-04"  # learning rate chosen in Experiment 2


def load(model, seed):
    folder = ROOT / "results" / f"{model}_s{seed}{SUFFIX}"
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


def scores(p, y):
    """Accuracy, top-5 accuracy and macro-F1 in percent."""
    top5 = np.argpartition(-p, 5, axis=1)[:, :5]
    return 100 * np.array([(p.argmax(1) == y).mean(), (top5 == y[:, None]).any(1).mean(),
                           f1_score(y, p.argmax(1), average="macro")])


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

    # Every system gets 3 sets of probabilities, one per seed (or seed pair)
    systems, size = {}, {}
    for m in MODELS:
        systems[m] = [probs[m, s][split] for s in SEEDS]
        size[m] = params[m]

    diversity = []
    for a, b in combinations_with_replacement(MODELS, 2):
        # Same model twice: use different seeds. Different models: use the same seed.
        pairs = [(s, (s + 1) % 3 if a == b else s) for s in SEEDS]
        soft, weighted, weights, stats = [], [], [], []
        for i, j in pairs:
            pa, pb = probs[a, i], probs[b, j]
            soft.append((pa[split] + pb[split]) / 2)
            if a != b:
                w = best_weight(pa["val"], pb["val"], y["val"])
                weights.append(w)
                weighted.append(w * pa[split] + (1 - w) * pb[split])
            ya, yb = pa[split].argmax(1), pb[split].argmax(1)
            wrong_a, wrong_b = ya != target, yb != target
            stats.append([(ya != yb).mean(), np.corrcoef(wrong_a, wrong_b)[0, 1],
                          (wrong_a & wrong_b).mean(), 1 - (wrong_a & wrong_b).mean()])
        name = f"{a} + {b}"
        systems[f"{name} (soft)"], size[f"{name} (soft)"] = soft, params[a] + params[b]
        if weighted:
            systems[f"{name} (weighted)"] = weighted
            size[f"{name} (weighted)"] = params[a] + params[b]
            print(f"Weight of {a} in {name}, per seed:", [round(float(w), 2) for w in weights])
        d = np.mean(stats, axis=0)
        diversity.append({"pair": name, "disagree_%": f"{100 * d[0]:.1f}",
                          "error_correlation": f"{d[1]:.3f}", "both_wrong_%": f"{100 * d[2]:.1f}",
                          "one_correct_%": f"{100 * d[3]:.1f}"})

    systems["all three (soft)"] = [sum(probs[m, s][split] for m in MODELS) / 3 for s in SEEDS]
    size["all three (soft)"] = sum(params.values())

    rows = []
    for name, runs in systems.items():
        r = np.array([scores(q, target) for q in runs])
        cells = [f"{a:.2f} ± {b:.2f}" for a, b in zip(r.mean(0), r.std(0, ddof=1))]
        rows.append({"system": name, "params_M": f"{size[name]:.1f}",
                     **dict(zip(("accuracy", "top5", "macro_F1"), cells))})
    save(f"{split}_results", rows)

    # Trained without ImageNet weights (1 seed)
    rows = []
    for m in MODELS:
        if (ROOT / f"results/{m}_scratch_norm_s0{SUFFIX}/logits.npz").exists():
            r = scores(load(f"{m}_scratch_norm", 0)[0][split], target)
            rows.append({"system": f"{m} from scratch",
                         **dict(zip(("accuracy", "top5", "macro_F1"), (f"{v:.2f}" for v in r)))})
    if rows:
        save(f"{split}_scratch", rows)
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
        ("maxvit_t + maxvit_t (soft)", "resnet50 + maxvit_t (soft)"),  # strength or diversity?
        ("maxvit_t + maxvit_t (soft)", "maxvit_t"),  # does a second hybrid help?
    ]
    correct = {n: np.mean([q.argmax(1) == target for q in runs], axis=0) for n, runs in systems.items()}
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