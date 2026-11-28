"""CPU re-evaluation of the no-pretraining runs for the manuscript (no training).

Same procedures as example_cache/draw_example (Fig. 2a and the window shares in Sec. 5.2), example_grid
(Fig. 2b), gap_position (Fig. 3c,d) and per_variable_all (per-variable MAE, Sec. 5.5), but on the runs of
scripts/va_sri/dasfaa_nopt.py 'new' (no pretraining, MAE weight 0.5). Results are cached incrementally in
output/va_sri_dasfaa_nopt/infer_new.json; finished entries are not recomputed, missing runs are skipped.

  CUDA_VISIBLE_DEVICES= python -m scripts.va_sri.dasfaa_nopt_infer [example grid gap pervar]
"""
from __future__ import annotations

import argparse
import json
import statistics as st

import numpy as np
import torch

from data.datasets import ImputationDataset
from scripts.va_sri.example_cache import SAITS_CKPT, VAR, pick
from scripts.va_sri.example_grid import PANELS, QUANTILES, load_model
from scripts.va_sri.gap_position import RUNS, evaluate
from scripts.va_sri.per_variable import ROOT, saits_per_var
from scripts.va_sri.train import make_loader, mask_kwargs
from utils.interp import linear_interp_torch

OUT = ROOT / "output/va_sri_dasfaa_nopt"
CACHE = OUT / "infer_new.json"
FULL = "ft_{d}_s{s}_none_beta_g_final3"
ZERO = "ft_{d}_s{s}_none_beta_g_f3_e00"
DS = ("etth1", "etth2", "ettm1", "ettm2", "weather")


def done(name):
    return (RUNS / name / "result.json").exists() and (RUNS / name / "best.pt").exists()


def segment(w_mask):
    gi = np.where(w_mask)[0]
    return gi, max(gi.min() - 14, 0), min(gi.max() + 15, len(w_mask))


@torch.no_grad()
def example(res):
    """ETTh2, seed 42, OT: share of windows in which VA-SRI beats the skeleton / tuned SAITS, and Fig. 2(a) curves."""
    if "example" in res or not done(FULL.format(d="etth2", s=42)):
        return
    from pypots.imputation import SAITS
    va, cfg, test = load_model(RUNS / FULL.format(d="etth2", s=42))
    c = test.shape[1]
    sa = SAITS(n_steps=96, n_features=c, n_layers=3, d_model=128, d_ffn=256, n_heads=4, d_k=32, d_v=32,
               dropout=0.1, attn_dropout=0.0, ORT_weight=1.0, MIT_weight=1.0, batch_size=64, epochs=1, device="cpu").model
    sa.load_state_dict(torch.load(SAITS_CKPT, map_location="cpu", weights_only=False)["model"])
    sa.eval()
    d = {k: [] for k in ("X", "T", "S", "VA", "SA")}
    for x, truth, target, _ in make_loader(ImputationDataset(test, mode="test", **mask_kwargs(cfg)), False, 0):
        x = x.float()
        d["X"].append(truth.numpy()); d["T"].append(target.numpy())
        d["S"].append(linear_interp_torch(x[..., :c], x[..., c:]).numpy())
        d["VA"].append(va.forward_recon_refine(x)[1].numpy())
        d["SA"].append(sa.forward({"X": x[..., :c], "missing_mask": x[..., c:]}, diagonal_attention_mask=True,
                                  training=False)["imputed_data"].numpy())
    d = {k: np.concatenate(v) for k, v in d.items()}
    m = d["T"][:, :, VAR]; has = m.sum(1) > 0
    E = {k: (((d[k][:, :, VAR] - d["X"][:, :, VAR]) ** 2 * m).sum(1) / np.maximum(m.sum(1), 1))[has] for k in ("S", "VA", "SA")}
    out = dict(windows=int(has.sum()), va_lt_skeleton=float(np.mean(E["VA"] < E["S"])), va_lt_saits=float(np.mean(E["VA"] < E["SA"])),
               panels=[])
    for w in pick(d, QUANTILES):
        gap = d["T"][w, :, VAR] > 0
        gi, a, b = segment(gap)
        X, S, V, A = (d[n][w, :, VAR] for n in ("X", "S", "VA", "SA"))
        e = lambda P: float(((P - X) ** 2)[gap].mean())
        out["panels"].append(dict(window=w, t=list(range(a, b)), gap=[int(gi.min()), int(gi.max())], x=X[a:b].tolist(),
                                  s=S[a:b].tolist(), va=V[a:b].tolist(), sa=A[a:b].tolist(), mse_va=e(V), mse_sa=e(A)))
    res["example"] = out
    print("example", {k: v for k, v in out.items() if k != "panels"}, flush=True)


@torch.no_grad()
def grid(res):
    """Fig. 2(b): full model vs the same encoder without the skeleton (factorial arm e00), seed 42."""
    for ds, var, vname in PANELS:
        key = f"grid_{ds}"
        if key in res or not (done(FULL.format(d=ds.lower(), s=42)) and done(ZERO.format(d=ds.lower(), s=42))):
            continue
        full, cfg, test = load_model(RUNS / FULL.format(d=ds.lower(), s=42))
        zero, _, _ = load_model(RUNS / ZERO.format(d=ds.lower(), s=42))
        c = test.shape[1]
        d = {k: [] for k in ("X", "T", "S", "F", "Z")}
        for x, truth, target, _ in make_loader(ImputationDataset(test, mode="test", **mask_kwargs(cfg)), False, 0):
            x = x.float()
            d["X"].append(truth[..., var].numpy()); d["T"].append(target[..., var].numpy())
            d["S"].append(linear_interp_torch(x[..., :c], x[..., c:])[..., var].numpy())
            d["F"].append(full.forward_recon_refine(x)[1][..., var].numpy())
            d["Z"].append(zero.forward_recon_refine(x)[1][..., var].numpy())
        d = {k: np.concatenate(v) for k, v in d.items()}
        m = d["T"] > 0; has = m.sum(1) > 0
        err = lambda P: ((P - d["X"]) ** 2 * m).sum(1) / np.maximum(m.sum(1), 1)
        es, ef, ez = err(d["S"]), err(d["F"]), err(d["Z"])
        idx = np.where(has)[0]; order = idx[np.argsort(es[idx])]
        out = dict(variable=vname, windows=int(has.sum()), full_lt_zero=float(np.mean(ef[idx] < ez[idx])), panels=[])
        for q in QUANTILES:
            w = int(order[int(q * (len(order) - 1))])
            gi, a, b = segment(m[w])
            out["panels"].append(dict(window=w, t=list(range(a, b)), gap=[int(gi.min()), int(gi.max())],
                                      x=d["X"][w, a:b].tolist(), s=d["S"][w, a:b].tolist(), f=d["F"][w, a:b].tolist(),
                                      z=d["Z"][w, a:b].tolist(), mse_f=float(ef[w]), mse_z=float(ez[w])))
        res[key] = out
        print(key, {k: v for k, v in out.items() if k != "panels"}, flush=True)


def gap(res):
    """Fig. 3(c,d): error by position in the 24-step gap, full design vs zero-input/absolute arm, seeds 42-44."""
    g = res.setdefault("gap", {})
    for ds in DS:
        for s in (42, 43, 44):
            for name, skel in ((FULL.format(d=ds, s=s), True), (ZERO.format(d=ds, s=s), False)):
                if name in g or not done(name):
                    continue
                g[name] = evaluate(RUNS / name, with_skeleton=skel)
                print(name, round(g[name]["total"], 5), flush=True)
                CACHE.write_text(json.dumps(res))


@torch.no_grad()
def per_var_mae(run):
    model, cfg, test = load_model(run)
    from scripts.va_sri.data import load_splits
    _, _, _, scaler = load_splits(cfg.dataset)
    c = test.shape[1]
    std = torch.as_tensor(scaler.std, dtype=torch.float64)
    s, n = torch.zeros(c, dtype=torch.float64), torch.zeros(c, dtype=torch.float64)
    for x, truth, target, _ in make_loader(ImputationDataset(test, mode="test", **mask_kwargs(cfg)), False, 0):
        _, pred = model.forward_recon_refine(x.float())
        mm = target.double()
        s += ((pred.double() - truth.double()).abs() * std * mm).sum((0, 1))
        n += mm.sum((0, 1))
    total, ref = float(s.sum() / n.sum()), json.loads((run / "result.json").read_text())["test"]["mae"]
    assert abs(total - ref) <= 1e-3 * ref, (run.name, total, ref)        # CPU re-evaluation reproduces the run
    return (s / n).tolist(), scaler.std.tolist()


def pervar(res):
    """Per-variable original-scale MAE vs SAITS-blocksup (tuned loss and its own MAE loss), seeds 42-46."""
    pv = res.setdefault("pervar_runs", {})
    for ds in DS:
        for s in (42, 43, 44, 45, 46):
            name = FULL.format(d=ds, s=s)
            if name in pv or not done(name):
                continue
            pv[name] = per_var_mae(RUNS / name)
            print(name, "per-variable done", flush=True)
            CACHE.write_text(json.dumps(res))
    out = {}
    for ds in DS:
        names = [FULL.format(d=ds, s=s) for s in (42, 43, 44, 45, 46)]
        if not all(n in pv for n in names):
            continue
        va = [pv[n][0] for n in names]; std = pv[names[0]][1]
        var = [x * x for x in std]
        r = {"variance_share": [x / sum(var) for x in var], "va": [st.mean(v[j] for v in va) for j in range(len(std))]}
        for key, pat in (("tuned", "saits_plain_msemae_{d}_s{s}"), ("mae", "saits_plain_final_{d}_s{s}")):
            sa = [saits_per_var(ROOT / "experiments/va_sri/final" / pat.format(d=ds, s=s) / "log") for s in (42, 43, 44, 45, 46)]
            rel = [[100 * (va[i][j] / sa[i][j] - 1) for i in range(5)] for j in range(len(std))]
            r[key] = {"mae": [st.mean(x[j] for x in sa) for j in range(len(std))], "rel": [st.mean(x) for x in rel],
                      "wins": [sum(v < 0 for v in x) for x in rel]}
        out[ds] = r
    res["pervar"] = out


def main(parts):
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    for p in parts:
        {"example": example, "grid": grid, "gap": gap, "pervar": pervar}[p](res)
        CACHE.write_text(json.dumps(res))
    print("wrote", CACHE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", metavar="PART", help="example, grid, gap or pervar (default: all)")
    parts = parser.parse_args().parts
    unknown = set(parts) - {"example", "grid", "gap", "pervar"}
    if unknown:
        parser.error("unknown analysis: " + ", ".join(sorted(unknown)))
    main(parts or ["example", "grid", "gap", "pervar"])
