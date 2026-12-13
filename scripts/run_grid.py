"""The experiment. One cell = one (channel, shortcut strength, fold).

Per cell: train a dense network on data carrying the shortcut at that strength, then make it
small four ways and measure, for every resulting model, its predictions on every test image
under every shortcut state. Raw predictions are saved, so every metric and interval in the
paper is recomputed from them and nothing depends on numbers printed during the run.

    python scripts/run_grid.py --folds 0 --channels tag --strengths 0.3333 1.0
    python scripts/run_grid.py                      the whole grid, resumable

Cells already on disk are skipped.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csr import compress, shortcuts  # noqa: E402
from csr.models import ResNet18, n_params  # noqa: E402

DATA = ROOT / "data" / "processed" / "brain"
DEV = "cuda"
K = 3
N_FOLDS = 5
TAG = 12
SPARSITIES = [0.5, 0.75, 0.9, 0.95, 0.98]
BITS = [8, 6, 5, 4, 3, 2]
WIDTHS = [0.5, 0.25, 0.125]


def folds_by_patient(groups: np.ndarray) -> np.ndarray:
    """Fold index per sample. A patient is in exactly one fold."""
    uniq = np.unique(groups)
    perm = np.random.default_rng(0).permutation(uniq)
    fold_of = {g: i % N_FOLDS for i, g in enumerate(perm)}
    return np.array([fold_of[g] for g in groups])


def load_variants(channel: str) -> torch.Tensor:
    """(K, N, H, W) uint8 on the GPU: every image under every state of this channel."""
    if channel == "tag":
        base = np.load(DATA / "base.npy")
        v = np.stack([np.stack([shortcuts.apply_corner_tag(a, s, K, TAG) for a in base])
                      for s in range(K)])
    else:
        v = np.load(DATA / f"{channel}.npy")
    return torch.from_numpy(v).to(DEV)


def to_input(x: torch.Tensor) -> torch.Tensor:
    return ((x.float() / 255.0 - 0.2) / 0.25).unsqueeze(1).contiguous(memory_format=torch.channels_last)


def train(model, V, idx, states, labels, epochs, lr, gen, teacher=None, masks=None,
          batch=64, T=4.0, alpha=0.9):
    """SGD with cosine decay. `teacher` switches on distillation; `masks` keeps pruned weights at zero."""
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4, nesterov=True)
    steps = epochs * (len(idx) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler()
    for _ in range(epochs):
        perm = torch.randperm(len(idx), device=DEV, generator=gen)
        for b in range(len(idx) // batch):
            j = perm[b * batch:(b + 1) * batch]
            x = to_input(V[states[j], idx[j]])
            flip = torch.rand(len(j), device=DEV, generator=gen) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
            y = labels[idx[j]]
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(x)
                loss = F.cross_entropy(out, y)
                if teacher is not None:
                    with torch.no_grad():
                        t = teacher(x)
                    kd = F.kl_div(F.log_softmax(out.float() / T, 1), F.softmax(t.float() / T, 1),
                                  reduction="batchmean") * T * T
                    loss = alpha * kd + (1 - alpha) * loss
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if masks is not None:
                compress.apply_masks(model, masks)
    model.eval()
    return model


@torch.no_grad()
def predict_all_states(model, V, idx) -> np.ndarray:
    """(K, n) predictions: every test image under every shortcut state."""
    model.eval()
    out = np.empty((K, len(idx)), np.int8)
    for s in range(K):
        preds = []
        for b in range(0, len(idx), 256):
            with torch.autocast("cuda", dtype=torch.float16):
                preds.append(model(to_input(V[s, idx[b:b + 256]])).argmax(1))
        out[s] = torch.cat(preds).cpu().numpy()
    return out


@torch.no_grad()
def feats(model, V, idx, states) -> torch.Tensor:
    model.eval()
    fs = []
    for b in range(0, len(idx), 256):
        with torch.autocast("cuda", dtype=torch.float16):
            fs.append(model.features(to_input(V[states[b:b + 256], idx[b:b + 256]])).float())
    return torch.cat(fs)


def probe(model, V, tr, te, labels, gen) -> dict:
    """Is the shortcut state, and is the class, linearly readable from the last features?

    The probe is fitted on training images given a uniformly random state, so state and
    class are independent in the probe's data and one cannot be read off the other.
    """
    s_tr = torch.randint(0, K, (len(tr),), device=DEV, generator=gen)
    s_te = torch.randint(0, K, (len(te),), device=DEV, generator=gen)
    f_tr, f_te = feats(model, V, tr, s_tr), feats(model, V, te, s_te)
    mu, sd = f_tr.mean(0), f_tr.std(0).clamp_min(1e-6)
    f_tr, f_te = (f_tr - mu) / sd, (f_te - mu) / sd
    out = {}
    for name, y_tr, y_te in (("state", s_tr, s_te), ("class", labels[tr], labels[te])):
        with torch.enable_grad():
            lin = torch.nn.Linear(f_tr.shape[1], K).to(DEV)
            opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = F.cross_entropy(lin(f_tr), y_tr) + 1e-3 * lin.weight.pow(2).sum()
                loss.backward()
                return loss
            opt.step(closure)
        out[f"probe_{name}"] = float((lin(f_te).argmax(1) == y_te).float().mean())
    return out


def summarise(P: np.ndarray, y: np.ndarray) -> dict:
    """Headline numbers for the log. The paper's numbers are recomputed from the saved P."""
    n = len(y)
    aligned = P[y, np.arange(n)]
    wrong = np.array([[s for s in range(K) if s != c] for c in y]).T  # (K-1, n)
    cf = P[wrong, np.arange(n)]
    return {"aligned_acc": float(np.mean(aligned == y)),
            "cf_acc": float(np.mean(cf == y)),
            "sfr": float(np.mean(cf == wrong)),
            "flip": float(np.mean(cf != aligned))}


def run_cell(channel, strength, fold, V, labels_np, fold_idx, epochs, out_dir):
    tag = f"{channel}_s{strength:.4f}_f{fold}"
    if (out_dir / f"{tag}.json").exists():
        return
    t0 = time.time()
    seed = 1000 * fold + {"tag": 1, "jpeg": 2, "resample": 3}[channel] * 100 + int(round(strength * 97))
    torch.manual_seed(seed)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    rng = np.random.default_rng(seed)

    tr_np, te_np = np.flatnonzero(fold_idx != fold), np.flatnonzero(fold_idx == fold)
    tr, te = torch.from_numpy(tr_np).to(DEV), torch.from_numpy(te_np).to(DEV)
    labels = torch.from_numpy(labels_np).to(DEV)
    st_np = shortcuts.assign_states(labels_np[tr_np], K, strength, rng)
    states = torch.from_numpy(st_np).to(DEV)
    y_te = labels_np[te_np]
    local = torch.arange(len(tr), device=DEV)  # train() indexes states by position

    # train() gathers V[states[j], idx[j]] and labels[idx[j]]; give it train-local views
    Vtr = V[:, tr]
    ltr = labels[tr]

    preds, rows = {}, []

    def record(name, model, method, level, do_probe=True):
        P = predict_all_states(model, V, te)
        preds[name] = P
        row = {"model": name, "method": method, "level": level, **summarise(P, y_te)}
        if do_probe:
            row.update(probe(model, V, tr, te, labels, gen))
        rows.append(row)

    def fit(model, **kw):
        return train(model.to(DEV).to(memory_format=torch.channels_last), Vtr, local, states,
                     ltr, gen=gen, **kw)

    dense = fit(ResNet18(K, 1.0), epochs=epochs, lr=0.05)
    record("dense", dense, "dense", 0.0)
    dense_state = copy.deepcopy(dense.state_dict())
    total = n_params(dense)

    # 1. magnitude pruning, one shot from the dense weights, no fine-tuning
    for sp in SPARSITIES:
        m = ResNet18(K, 1.0).to(DEV).to(memory_format=torch.channels_last)
        m.load_state_dict(dense_state)
        compress.apply_masks(m, compress.global_magnitude_masks(m, sp))
        record(f"prune1_{sp}", m.eval(), "prune_oneshot", sp, do_probe=False)

    # 2. iterative magnitude pruning with fine-tuning between levels
    m = ResNet18(K, 1.0).to(DEV).to(memory_format=torch.channels_last)
    m.load_state_dict(dense_state)
    for sp in SPARSITIES:
        masks = compress.global_magnitude_masks(m, sp)
        compress.apply_masks(m, masks)
        fit(m, epochs=max(2, epochs // 5), lr=0.01, masks=masks)
        record(f"pruneft_{sp}", m, "prune_finetune", sp)

    # 3. weight quantisation after training
    for b in BITS:
        m = ResNet18(K, 1.0).to(DEV).to(memory_format=torch.channels_last)
        m.load_state_dict(dense_state)
        compress.quantize_weights_(m, b)
        record(f"quant_{b}", m.eval(), "quantise", b, do_probe=False)

    # 4. distillation into a narrower student, 5. the same narrow network trained directly
    dense.eval()
    for w in WIDTHS:
        s = fit(ResNet18(K, w), epochs=epochs, lr=0.05, teacher=dense)
        record(f"distill_{w}", s, "distill", w)
        s = fit(ResNet18(K, w), epochs=epochs, lr=0.05)
        record(f"width_{w}", s, "width", w)
        rows[-1]["params_frac"] = rows[-2]["params_frac"] = n_params(s) / total

    np.savez_compressed(out_dir / f"{tag}.npz", y=y_te, groups=np.load(DATA / "groups.npy")[te_np],
                        **preds)
    meta = {"channel": channel, "strength": strength, "fold": fold, "seed": seed,
            "epochs": epochs, "n_train": len(tr_np), "n_test": len(te_np),
            "train_agreement": float(np.mean(st_np == labels_np[tr_np])),
            "seconds": round(time.time() - t0, 1), "rows": rows}
    (out_dir / f"{tag}.json").write_text(json.dumps(meta, indent=1))
    d = rows[0]
    print(f"{tag}  {meta['seconds']:.0f}s  dense acc {d['aligned_acc']:.3f} sfr {d['sfr']:.3f}"
          f" | prune98 sfr {next(r['sfr'] for r in rows if r['model'] == 'pruneft_0.98'):.3f}"
          f" | width.125 sfr {next(r['sfr'] for r in rows if r['model'] == 'width_0.125'):.3f}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(N_FOLDS)))
    ap.add_argument("--channels", nargs="+", default=["tag", "jpeg", "resample"])
    ap.add_argument("--strengths", type=float, nargs="+", default=[1 / 3, 0.8, 0.95, 1.0])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--out", default="results/brain_resnet18")
    a = ap.parse_args()

    out_dir = ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    labels = np.load(DATA / "labels.npy")
    groups = np.load(DATA / "groups.npy")
    fold_idx = folds_by_patient(groups)
    for f in range(N_FOLDS):  # asserted, not assumed
        assert not set(groups[fold_idx == f]) & set(groups[fold_idx != f])
    # one channel at a time, all folds, so each channel can be analysed as soon as it is done
    for ch in a.channels:
        V = load_variants(ch)
        for s in a.strengths:
            for fold in a.folds:
                run_cell(ch, s, fold, V, labels, fold_idx, a.epochs, out_dir)
        del V
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
