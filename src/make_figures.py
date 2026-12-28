"""Make the report figures from the saved logs and tables. No GPU needed."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = {  # name, colour
    "resnet50": ("ResNet-50", "#257de0"),
    "swin_t": ("Swin-T", "#f47230"),
    "maxvit_t": ("MaxViT-T", "#00b894"),
}
INK, GREY, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
    "xtick.color": GREY, "ytick.color": GREY, "axes.spines.top": False,
    "axes.spines.right": False, "axes.axisbelow": True, "grid.color": GRID,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def read(path):
    with open(ROOT / "results" / path, newline="") as fh:
        return list(csv.DictReader(fh))


def log(run, column):
    return np.array([float(r[column]) for r in read(f"{run}/log.csv")])


def save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    for ending in ("pdf", "png"):  # pdf for LaTeX, png for slides
        fig.savefig(ROOT / f"figures/{name}.{ending}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", name)


def pretty(system):
    text = system.replace(" (soft)", "").replace("all three", "All three")
    for key, (label, _) in MODELS.items():
        text = text.replace(key, label)
    return text


def test_table():
    """{system: (mean, std, parameters)} for single models and soft voting."""
    table = {}
    for r in read("tables/test_results.csv"):
        if "weighted" not in r["system"]:
            mean, std = (float(v) for v in r["accuracy"].split(" ± "))
            table[r["system"]] = (mean, std, float(r["params_M"]))
    return table


def fig_accuracy():
    table = test_table()
    same = [s for s in table if s in {f"{m} + {m} (soft)" for m in MODELS}]
    mixed = [s for s in table if s not in MODELS and s not in same]
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    y, ticks, labels = 0, [], []
    groups = (("Single model", list(MODELS)), ("Same model twice", same), ("Different models", mixed))
    for title, systems in groups:
        ax.text(-0.02, y, title, transform=ax.get_yaxis_transform(), ha="right", va="center", weight="bold")
        y += 1
        for s in systems:
            mean, std, params = table[s]
            ax.errorbar(mean, y, xerr=std, fmt="o", ms=7, color="#257de0", ecolor=GREY, elinewidth=1.2, capsize=2)
            ax.text(1.02, y, f"{mean:.2f}", transform=ax.get_yaxis_transform(), va="center")
            ax.text(1.14, y, f"{params:.1f} M", transform=ax.get_yaxis_transform(), va="center", color=GREY)
            ticks.append(y)
            labels.append(pretty(s))
            y += 1
        y += 0.4
    ax.text(1.02, -0.9, "Mean", transform=ax.get_yaxis_transform(), va="center", color=GREY)
    ax.text(1.14, -0.9, "Parameters", transform=ax.get_yaxis_transform(), va="center", color=GREY)
    ax.set_yticks(ticks, labels, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y - 0.4, -0.6)
    ax.set_xlim(79.5, 84.5)
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Test accuracy in % (mean ± standard deviation over 3 seeds)")
    save(fig, "test_accuracy")


def fig_learning_curves():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), constrained_layout=True)
    epochs = np.arange(1, 31)
    for m, (label, colour) in MODELS.items():
        runs = [f"{m}_s{s}_lr3e-04" for s in (0, 1, 2)]
        axes[0].plot(epochs, np.mean([log(r, "train_loss") for r in runs], axis=0), color=colour, lw=2, label=label)
        axes[1].plot(epochs, 100 * np.mean([log(r, "val_acc") for r in runs], axis=0), color=colour, lw=2, label=label)
    axes[0].set_ylabel("Training loss")
    axes[1].set_ylabel("Validation accuracy in %")
    axes[1].set_ylim(50, 86)
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_xlim(1, 30)
        ax.set_xticks([1, 10, 20, 30])
        ax.grid(axis="y")
    axes[0].legend(loc="upper right")
    save(fig, "learning_curves")


def fig_learning_rate():
    rates = {3e-5: "_lr3e-05", 1e-4: "", 3e-4: "_lr3e-04", 1e-3: "_lr1e-03"}
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    for m, (label, colour) in MODELS.items():
        best = [100 * log(f"{m}_s0{ending}", "val_acc").max() for ending in rates.values()]
        ax.plot(list(rates), best, "o-", color=colour, lw=2, ms=6, label=label)
    ax.axvline(3e-4, color=GREY, lw=1, ls=":", zorder=0)
    ax.text(3.15e-4, 61.5, "chosen", color=GREY, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks(list(rates), ["3e-5", "1e-4", "3e-4", "1e-3"])
    ax.minorticks_off()
    ax.set_xlabel("Learning rate (log scale)")
    ax.set_ylabel("Best validation accuracy in %")
    ax.set_ylim(61, 86)
    ax.grid(axis="y")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.1))
    save(fig, "learning_rate")


def fig_diversity():
    table = test_table()
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for r in read("tables/test_diversity.csv"):
        a, b = r["pair"].split(" + ")
        gain = table[f"{r['pair']} (soft)"][0] - (table[a][0] + table[b][0]) / 2
        x = float(r["error_correlation"])
        ax.plot(x, gain, "o", ms=8, mfc="white" if a == b else "#257de0", mec="#257de0", mew=1.8)
        below = r["pair"] == "swin_t + swin_t"
        left = r["pair"] == "resnet50 + resnet50" or below
        ax.annotate(pretty(r["pair"]), (x, gain), xytext=(-9 if left else 9, -9 if r["pair"] == "resnet50 + resnet50" else 6 if below else 0),
                    textcoords="offset points", ha="right" if left else "left", va="center", fontsize=8)
        print(f"  {pretty(r['pair']):22} correlation {x:.3f}  gain {gain:+.2f}")
    ax.plot([], [], "o", ms=7, mfc="#257de0", mec="#257de0", label="Different models")
    ax.plot([], [], "o", ms=7, mfc="white", mec="#257de0", mew=1.8, label="Same model, two seeds")
    ax.set_xlim(0.61, 0.79)
    ax.set_ylim(0.6, 2.2)
    ax.grid()
    ax.set_xlabel("Error correlation (lower = more different mistakes)")
    ax.set_ylabel("Gain over the average\nof the two members (points)")
    ax.legend(loc="upper right")
    save(fig, "diversity_gain")


if __name__ == "__main__":
    fig_accuracy()
    fig_learning_curves()
    fig_learning_rate()
    fig_diversity()