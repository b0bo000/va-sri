"""Aggregate the scratch-trained VA-SRI runs and baselines for the manuscript.

Run ``python -m scripts.va_sri.dasfaa_nopt new`` after generating experiment
results. The ``old`` mode reads the earlier pretrained configuration. A table
cell is marked -- if any required seed is missing. Output goes to
``output/va_sri_dasfaa_nopt/``.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st

from scripts.va_sri.render_paper import (DS, FIN, G_CF, G_SP, G_SPA, G_TN, LIN, NAME, ROOT, S3, S5,
                                         frozen, num, ranked, saits, va)

TPL = {
    "old": dict(final="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_final2", mse_only="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_final",
                e00="ft_{d}_s{s}_none_beta_g_f2_e00", e10="ft_{d}_s{s}_none_beta_g_f2_e10",
                e01="ft_{d}_s{s}_none_beta_g_f2_e01", e11="ft_{d}_s{s}_none_beta_g_f2_nopre",
                novga="ft_{d}_s{s}_pre_p2ett_s{s}_off_f2_novga", noid="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_f2_noid",
                nopre="ft_{d}_s{s}_none_beta_g_f2_nopre",
                len="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_f2_b@", pat="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_f2_@",
                tune="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_ema_uw@", enc="ft_{d}_s{s}_pre_p2ett_s{s}_beta_g_ema"),
    "new": dict(final="ft_{d}_s{s}_none_beta_g_final3", mse_only="ft_{d}_s{s}_none_beta_g_final",
                e00="ft_{d}_s{s}_none_beta_g_f3_e00", e10="ft_{d}_s{s}_none_beta_g_f3_e10",
                e01="ft_{d}_s{s}_none_beta_g_f3_e01", e11="ft_{d}_s{s}_none_beta_g_final3",
                novga="ft_{d}_s{s}_none_off_f3_novga", noid="ft_{d}_s{s}_none_beta_g_f3_noid", nopre=None,
                len="ft_{d}_s{s}_none_beta_g_f3_b@", pat="ft_{d}_s{s}_none_beta_g_f3_@",
                tune="ft_{d}_s{s}_none_beta_g_ema_uw@", enc="ft_{d}_s{s}_none_beta_g_ema_abl"),
}
M3 = ("std_mse", "mse", "mae")


def backbone2(model, lr, tag):
    """TimeMixer++ / iTransformer (scripts/va_sri/run_backbone2.py, PyPOTS 1.5), lr chosen on ETTh2/ETTm1 validation."""
    pat = re.compile(rf"\[{tag}\] masked-MSE=([0-9.]+) \| masked-RMSE=[0-9.]+ \| masked-MAE=([0-9.]+) \(orig scale\)\n"
                     rf"\[{tag}\] masked-STD-MSE=([0-9.]+) \| masked-STD-RMSE=[0-9.]+ \| masked-STD-MAE=([0-9.]+)")
    def get(d, s):
        f = FIN / f"{model}_{d}_s{s}_lr{lr}" / "log"
        if not (f.parent / "DONE").exists():
            return None
        m = pat.findall(f.read_text())
        return dict(zip(("mse", "mae", "std_mse", "std_mae"), map(float, m[-1]))) if m else None
    return lambda d: (lambda s: get(d, s))


G_TM, G_IT = backbone2("timemixerpp", "3e-4", "TimeMixerPP"), backbone2("itransformer", "1e-3", "iTransformer")


def full(getter, seeds, metric):
    """Mean and SD over `seeds`, or None unless every seed is finished."""
    rs = [getter(s) for s in seeds]
    if any(r is None for r in rs):
        return None
    v = [r[metric] for r in rs]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def mean_(x):
    return None if x is None else x[0]


def rel(ga, gb, seeds, metric):
    """Mean over seeds of 100 (a/b - 1), number of seeds with a < b, and n; None unless all pairs exist."""
    p = [(ga(s), gb(s)) for s in seeds]
    if any(a is None or b is None for a, b in p):
        return None
    v = [100 * (a[metric] / b[metric] - 1) for a, b in p]
    return dict(mean=st.mean(v), wins=sum(x < 0 for x in v), n=len(v), sd=st.stdev(v) if len(v) > 1 else 0.0)


def pooled(ga_of_d, gb_of_d, seeds, metric, datasets=DS):
    """Same as rel(), pooled over datasets x seeds."""
    v = []
    for d in datasets:
        for s in seeds:
            a, b = ga_of_d(d)(s), gb_of_d(d)(s)
            if a is None or b is None:
                return None
            v.append(100 * (a[metric] / b[metric] - 1))
    return dict(mean=st.mean(v), wins=sum(x < 0 for x in v), n=len(v))


def main(mode):
    T = TPL[mode]
    V = lambda key: (lambda d: (lambda s: va(T[key], d, s)))           # getter factory for a VA-SRI variant
    VL = lambda bl: (lambda d: (lambda s: va(T["len"].replace("@", str(bl)), d, s)))
    VP = lambda m: (lambda d: (lambda s: va(T["pat"].replace("@", m), d, s)))
    G_VA = V("final")
    N, TAB = {"mode": mode}, {}

    # ---------------------------------------------------------------- Table tab:tuning (VA-SRI rows)
    tags = (("$3\\times10^{-4}$", "0", ""), ("$1\\times10^{-4}$", "0", "_lr1e-4"), ("$1\\times10^{-3}$", "0", "_lr1e-3"),
            ("$2\\times10^{-3}$", "0", "_lr2e-3"), ("$1\\times10^{-3}$", "0.5", "_lr1e-3_mae0.5"),
            ("$1\\times10^{-3}$", "1", "_lr1e-3_mae1"))
    tv = []
    for lr, w, tag in tags:
        vals = []
        for d in ("etth2", "ettm1"):
            rs = [ROOT / "experiments/va_sri/runs" / T["tune"].replace("@", tag).format(d=d, s=s) / "result.json" for s in (42, 43)]
            vals.append(st.mean(json.loads(r.read_text())["val"]["std_mse"] for r in rs) if all(r.exists() for r in rs) else None)
        tv.append((lr, w, tag, vals))
    ok = [i for i, t in enumerate(tv) if None not in t[3]]
    best = min(ok, key=lambda i: sum(tv[i][3])) if len(ok) == len(tv) else None
    N["tuning"] = {f"lr{t[2] or '_lr3e-4'}": t[3] for t in tv}
    N["tuning_selected"] = None if best is None else tv[best][2]
    TAB["tuning"] = [f"VA-SRI & {lr} & ours & MSE $+\\,{w}{{\\times}}$MAE & 42--43 & "
                     + " & ".join("--" if x is None else f"{x:.4f}" for x in v)
                     + (" & $\\checkmark$ \\\\" if i == best else " & \\\\") for i, (lr, w, _, v) in enumerate(tv)]

    # ---------------------------------------------------------------- Table tab:main
    rows = [("VA-SRI", G_VA), ("SAITS-blocksup", G_SP), ("SAITS-blocksup\\tnote{a}", G_SPA)]
    others = [("ImputeFormer", "ImputeFormer"), ("BRITS-strict", "BRITS-strict"), ("M-RNN-strict", "MRNN-strict"),
              ("GP-VAE-strict", "GPVAE-strict")]
    tail = [("TimesNet", G_TN), ("Crossformer", G_CF)] + ([("TimeMixer++", G_TM), ("iTransformer", G_IT)] if mode == "new" else [])
    means = {}                                   # (label, metric) -> [per dataset]
    for metric, src in (("std_mse", "std_mse_table_en.tex"), ("mse", "main_table_en.tex"), ("mae", "mae_table_en.tex")):
        for lab, g in rows + tail:
            means[(lab, metric)] = [mean_(full(g(d), S5, metric)) for d in DS]
        for lab, key in others:
            fr = frozen(src, key)
            means[(lab, metric)] = [c[0] for c in fr] if fr else [None] * len(DS)
        means[("Linear interpolation", metric)] = [mean_(full(lambda s, d=d: LIN.get(NAME[d], {}).get(str(s)), S5, metric)) for d in DS]
    order = [r[0] for r in rows] + [o[0] for o in others] + [t[0] for t in tail] + ["Linear interpolation"]
    cols = []
    for j in range(len(DS)):
        cols += [[means[(lab, "std_mse")][j] for lab in order], [means[(lab, "mse")][j] for lab in order]]
    fc = ranked(cols, [3, "auto"] * len(DS))
    body = [f"{lab} & " + " & ".join(c[i] for c in fc) + " \\\\" for i, lab in enumerate(order)]
    body.insert(3, "\\midrule"); body.insert(len(body) - 1, "\\midrule")
    TAB["main"] = body
    N["main_means"] = {f"{lab}|{m}": means[(lab, m)] for (lab, m) in means}
    N["vs_saits"] = {m: {NAME[d]: rel(G_VA(d), G_SP(d), S5, m) for d in DS} for m in M3}
    N["vs_saits_maeloss"] = {m: {NAME[d]: rel(G_VA(d), G_SPA(d), S5, m) for d in DS} for m in M3}
    N["vs_backbone"] = {lab: {m: pooled(G_VA, g, S5, m) for m in ("std_mse", "mse")} for lab, g in tail}
    N["vs_backbone_per_dataset"] = {lab: {NAME[d]: (rel(G_VA(d), g(d), S5, "std_mse") or {}).get("mean") for d in DS}
                                    for lab, g in tail}
    va_std = means[("VA-SRI", "std_mse")]
    exc = [100 * (means[(lab, "std_mse")][j] / va_std[j] - 1) for lab, _ in others for j in range(len(DS))
           if means[(lab, "std_mse")][j] is not None and va_std[j] is not None]
    N["others_min_excess_std"] = min(exc) if len(exc) == len(others) * len(DS) else None
    tl = [100 * (means[(lab, "std_mse")][j] / va_std[j] - 1) for lab, _ in tail for j in range(len(DS))
          if means[(lab, "std_mse")][j] is not None and va_std[j] is not None]
    N["backbones_min_excess_std"] = min(tl) if len(tl) == len(tail) * len(DS) else None

    # ---------------------------------------------------------------- Table tab:gaplength + Fig. 3(a,b)
    gl, fig3 = [], {"std_mse": {}, "mse": {}}
    for d in DS:
        line = []
        for bl in (12, 24, 48):
            if bl == 24:
                a, b = full(G_VA(d), S3, "std_mse"), full(G_SPA(d), S3, "std_mse")
            else:
                a = full(VL(bl)(d), S3, "std_mse")
                b = full(lambda s: saits(f"saits_plain_b{bl}_{d}_s{s}"), S3, "std_mse")
            line += [mean_(a), mean_(b)]
        cells = []
        for k in range(0, 6, 2):
            x, y = line[k], line[k + 1]
            if x is None or y is None:
                cells += ["--" if x is None else num(x, 4), "--" if y is None else num(y, 4)]
                continue
            cells += [f"\\textbf{{{num(x, 4)}}}" if x < y else num(x, 4), num(y, 4) if x < y else f"\\textbf{{{num(y, 4)}}}"]
        gl.append(f"{NAME[d]} & " + " & ".join(cells) + " \\\\")
        for metric in ("std_mse", "mse"):
            fig3[metric][NAME[d]] = {}
            for bl in (12, 24, 48):
                if bl == 24:
                    r = rel(G_VA(d), lambda s: saits(f"saits_plain_final_{d}_s{s}"), S3, metric)
                else:
                    r = rel(VL(bl)(d), lambda s: saits(f"saits_plain_b{bl}_{d}_s{s}"), S3, metric)
                fig3[metric][NAME[d]][bl] = None if r is None else (r["mean"], r["sd"])
    TAB["gaplength"] = gl
    N["fig3ab"] = fig3
    N["gain_vs_saits_by_length_std"] = {bl: {d: (None if fig3["std_mse"][d][bl] is None else -fig3["std_mse"][d][bl][0])
                                             for d in fig3["std_mse"]} for bl in (12, 24, 48)}

    # ---------------------------------------------------------------- Table tab:patterns + Electricity
    pt = []
    for d in ("etth2", "weather"):
        for i, mode_ in enumerate(("block_shared", "partial", "mixed")):
            cells = []
            for metric in ("std_mse", "std_mae"):
                a = mean_(full(VP(mode_)(d), S3, metric))
                b = mean_(full(lambda s: saits(f"saits_plain_{mode_}_{d}_s{s}"), S3, metric))
                if a is None or b is None:
                    cells += ["--" if a is None else num(a, 4), "--" if b is None else num(b, 4)]
                else:
                    cells += [f"\\textbf{{{num(a, 4)}}}" if a < b else num(a, 4), num(b, 4) if a < b else f"\\textbf{{{num(b, 4)}}}"]
            name = {"block_shared": "shared gap", "partial": "partially shared", "mixed": "mixed"}[mode_]
            pt.append(f"{NAME[d] if i == 0 else ''} & {name} & " + " & ".join(cells) + " \\\\")
        pt.append("\\midrule")
    cells = []
    for metric in ("std_mse", "std_mae"):
        a, b = mean_(full(G_VA("electricity"), S3, metric)), mean_(full(G_SP("electricity"), S3, metric))
        if a is None or b is None:
            cells += ["--" if a is None else num(a, 4), "--" if b is None else num(b, 4)]
        else:
            cells += [f"\\textbf{{{num(a, 4)}}}" if a < b else num(a, 4), num(b, 4) if a < b else f"\\textbf{{{num(b, 4)}}}"]
    pt.append("Electricity & independent gaps & " + " & ".join(cells) + " \\\\")
    TAB["patterns"] = pt
    N["electricity_vs_saits"] = {m: rel(G_VA("electricity"), G_SP("electricity"), S3, m) for m in ("std_mse", "std_mae")}
    # the paper quotes the reduction of the mean: 100 (1 - mean VA-SRI / mean SAITS)
    N["electricity_reduction_of_means"] = {}
    for m in ("std_mse", "std_mae"):
        a, b = mean_(full(G_VA("electricity"), S3, m)), mean_(full(G_SP("electricity"), S3, m))
        N["electricity_reduction_of_means"][m] = None if a is None or b is None else 100 * (1 - a / b)
    N["pattern_gain_std"] = {f"{NAME[d]}|{m_}": (lambda r: None if r is None else -r["mean"])(
        rel(VP(m_)(d), lambda s, d=d, m_=m_: saits(f"saits_plain_{m_}_{d}_s{s}"), S3, "std_mse"))
        for d in ("etth2", "weather") for m_ in ("block_shared", "partial", "mixed")}

    # ---------------------------------------------------------------- Table tab:factorial
    arms = (("Zero & Absolute", "e00"), ("Skeleton & Absolute", "e10"), ("Zero & Residual", "e01"), ("Skeleton & Residual", "e11"))
    fcols = [[mean_(full(V(k)(d), S3, "std_mse")) for _, k in arms] for d in DS]
    fr = ranked(fcols, [4] * len(DS))
    frows, N["factorial"] = [], {}
    for i, (lab, k) in enumerate(arms):
        if k == "e11":
            r = "--"
        else:
            p = pooled(V(k), V("e11"), S3, "std_mse")          # arm relative to the full design (table)
            q = pooled(V("e11"), V(k), S3, "std_mse")          # full design relative to the arm (text)
            N["factorial"][k] = dict(delta=None if p is None else p["mean"], full_vs_arm=None if q is None else q["mean"],
                                     full_wins=None if q is None else f"{q['wins']}/{q['n']}")
            r = "--" if p is None else f"${'+' if p['mean'] >= 0 else '-'}{abs(p['mean']):.1f}$"
        frows.append(f"{lab} & " + " & ".join(c[i] for c in fr) + f" & {r} \\\\")
    TAB["factorial"] = frows

    # ---------------------------------------------------------------- component ablation and loss (text only)
    N["ablation"] = {}
    for k in ("noid", "novga", "nopre"):
        if T[k] is None:
            continue
        p = pooled(V(k), G_VA, S3, "std_mse")
        N["ablation"][k] = None if p is None else dict(mean=p["mean"], worse=f"{p['n'] - p['wins']}/{p['n']}")
    N["objective"] = {}
    for m in ("std_mse", "mse"):
        p = pooled(G_VA, V("mse_only"), S5, m)
        N["objective"][m] = None if p is None else dict(mean=p["mean"], wins=f"{p['wins']}/{p['n']}",
                                                        per_dataset={NAME[d]: (rel(G_VA(d), V("mse_only")(d), S5, m) or {}).get("mean") for d in DS})

    # ---------------------------------------------------------------- skeleton energy (text, seed 42)
    energy_path = FIN / "skeleton_energy.json"
    N["energy24"] = {}
    if energy_path.is_file():
        energy = json.loads(energy_path.read_text())
        for d in DS:
            sk, mean_err = energy[NAME[d]]["24"]
            v = va(T["final"], d, 42)
            N["energy24"][NAME[d]] = dict(skeleton_over_mean=100 * sk / mean_err,
                                          removed=None if v is None else 100 * (1 - v["std_mse"] / sk))

    out = ROOT / "output/va_sri_dasfaa_nopt"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{mode}.json").write_text(json.dumps(N, indent=1))
    (out / f"{mode}_tables.tex").write_text("".join(f"% ---- {k}\n" + "\n".join(v) + "\n" for k, v in TAB.items()))
    return N, TAB


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=TPL.keys(), nargs="?", default="new")
    N, TAB = main(parser.parse_args().mode)
    for k, v in TAB.items():
        print(f"% ---- {k}"); print("\n".join(v))
    print(json.dumps({k: v for k, v in N.items() if k not in ("main_means", "fig3ab")}, indent=1, default=str))
