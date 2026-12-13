"""Recompute every number from the saved predictions and draw the figures.

    python scripts/analyse.py [results/brain_resnet18]

Writes summary.csv (one row per channel, strength, model, pooled over folds, with intervals
from a bootstrap over patients), per_fold.csv, and one figure per channel.

Every patient is in the test fold exactly once, so pooling the folds gives one prediction
per image per shortcut state for the whole dataset. The same patients are tested in every
cell, so differences between two models are bootstrapped as paired differences.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000
K = 3


def per_image(P: np.ndarray, y: np.ndarray) -> dict[str, np.ndarray]:
    """Per image contributions, so a metric is a mean and bootstraps by indexing."""
    n = len(y)
    ar = np.arange(n)
    aligned = P[y, ar]
    wrong = np.array([[s for s in range(K) if s != c] for c in y]).T
    cf = P[wrong, ar]
    return {"acc": (aligned == y).astype(float),
            "cf_acc": (cf == y).mean(0),
            "sfr": (cf == wrong).mean(0),
            "flip": (cf != aligned).mean(0)}


def boot_idx(groups: np.ndarray, rng) -> list[np.ndarray]:
    uniq = np.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in uniq}
    return [np.concatenate([members[g] for g in rng.choice(uniq, uniq.size)])
            for _ in range(N_BOOT)]


def ci(v: np.ndarray, idx) -> tuple[float, float]:
    b = np.array([v[i].mean() for i in idx])
    return tuple(np.quantile(b, [0.025, 0.975]))


def main(res_dir: Path) -> None:
    cells = defaultdict(dict)  # (channel, strength) -> fold -> (meta, npz)
    for jf in sorted(res_dir.glob("*_f*.json")):
        meta = json.loads(jf.read_text())
        cells[(meta["channel"], round(meta["strength"], 4))][meta["fold"]] = (
            meta, np.load(jf.with_suffix(".npz")))

    rows, fold_rows = [], []
    rng = np.random.default_rng(0)
    pooled = {}  # (channel, strength, model) -> per-image dict; only for complete cells
    for (ch, s), folds in sorted(cells.items()):
        for f, (meta, z) in folds.items():
            for r in meta["rows"]:
                fold_rows.append({"channel": ch, "strength": s, "fold": f, **r})
        if len(folds) < 5:
            print(f"{ch} s={s}: {len(folds)}/5 folds, not pooled")
            continue
        order = sorted(folds)
        y = np.concatenate([folds[f][1]["y"] for f in order])
        g = np.concatenate([folds[f][1]["groups"] for f in order])
        idx = boot_idx(g, rng)
        info = {r["model"]: r for r in folds[order[0]][0]["rows"]}
        for name in info:
            P = np.concatenate([folds[f][1][name] for f in order], axis=1)
            pooled[(ch, s, name)] = (per_image(P, y), idx)

    for (ch, s, name), (m, idx) in pooled.items():
        row = {"channel": ch, "strength": s, "model": name}
        for k, v in m.items():
            lo, hi = ci(v, idx)
            row.update({k: v.mean(), f"{k}_lo": lo, f"{k}_hi": hi})
        dense = pooled[(ch, s, "dense")][0]
        for k in ("acc", "sfr"):  # paired difference against the dense model of the same cell
            d = m[k] - dense[k]
            lo, hi = ci(d, idx)
            row.update({f"d_{k}": d.mean(), f"d_{k}_lo": lo, f"d_{k}_hi": hi})
        ctrl = pooled.get((ch, 0.3333, name))
        if ctrl is not None:  # reliance above what the same model shows with a useless shortcut
            d = m["sfr"] - ctrl[0]["sfr"]
            lo, hi = ci(d, idx)
            row.update({"excess_sfr": d.mean(), "excess_sfr_lo": lo, "excess_sfr_hi": hi})
        rows.append(row)

    pf = pd.DataFrame(fold_rows)
    pf.to_csv(res_dir / "per_fold.csv", index=False)
    if not rows:
        print("no complete cells yet; wrote per_fold.csv only")
        return
    df = pd.DataFrame(rows)
    meth = pf.drop_duplicates("model").set_index("model")[["method", "level"]]
    df = df.join(meth, on="model")
    df.to_csv(res_dir / "summary.csv", index=False)
    figures(df, res_dir)
    print(df[["channel", "strength", "model", "acc", "sfr", "d_acc", "d_sfr", "d_sfr_lo",
              "d_sfr_hi"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


def figures(df: pd.DataFrame, res_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # every method on one axis: fraction of the dense network's weights that remain
    def remaining(r):
        if r.method in ("prune_finetune", "prune_oneshot"):
            return 1 - r.level
        if r.method in ("distill", "width"):
            return r.level ** 2
        return np.nan

    df = df.assign(remaining=df.apply(remaining, axis=1))
    names = {"prune_finetune": "pruned, fine-tuned", "prune_oneshot": "pruned, no fine-tuning",
             "distill": "distilled, narrow", "width": "trained narrow"}
    for ch in df.channel.unique():
        strengths = [s for s in sorted(df.strength.unique()) if s > 0.34]
        fig, axes = plt.subplots(2, len(strengths), figsize=(4.2 * len(strengths), 6.4),
                                 sharex=True, squeeze=False)
        for j, s in enumerate(strengths):
            sub = df[(df.channel == ch) & (df.strength == s)]
            d = sub[sub.model == "dense"].iloc[0]
            for row, (col, label) in enumerate((("sfr", "shortcut following rate"),
                                                ("acc", "accuracy, shortcut aligned"))):
                ax = axes[row, j]
                ax.axhline(d[col], color="0.4", lw=1, ls="--", label="dense")
                for m, lab in names.items():
                    q = sub[sub.method == m].sort_values("remaining", ascending=False)
                    ax.errorbar(q.remaining, q[col], yerr=[q[col] - q[f"{col}_lo"],
                                q[f"{col}_hi"] - q[col]], marker="o", ms=3, lw=1.2,
                                capsize=2, label=lab)
                ax.set_xscale("log")
                ax.invert_xaxis()
                ax.set_ylim(-0.02, 1.02)
                if row == 0:
                    ax.set_title(f"shortcut agrees with label {s:.0%} of the time")
                else:
                    ax.set_xlabel("fraction of weights remaining")
                if j == 0:
                    ax.set_ylabel(label)
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"channel: {ch}")
        fig.tight_layout()
        fig.savefig(res_dir / f"fig_{ch}.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    main(ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/brain_resnet18"))
