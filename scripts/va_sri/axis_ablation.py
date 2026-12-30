"""Recompute the attention-axis contrast in Table B4 or print its training commands."""
import argparse
import csv
import json
import math
from pathlib import Path
import shlex
from statistics import mean

REFERENCE = Path(__file__).resolve().parents[2] / "results" / "axis_pairs.csv"
# Dataset -> (training epochs, imputation parameters, test targets).
SPECS = {
    "ETTh1": (200, 205592, 569352),
    "ETTh2": (200, 205592, 569352),
    "ETTm1": (100, 205592, 2325288),
    "ETTm2": (100, 205592, 2325288),
    "Weather": (100, 210044, 5264280),
}
SEEDS = (42, 43, 44)
AXES = ("time", "variable")
PAIRS = [(ds, seed) for ds in SPECS for seed in SEEDS]
COMMON = dict(vga="off", patience=0, schedule="const", ema=0.999, block_len=24,
              mask_mode="block", input_fill="skeleton", output="residual",
              unweighted=True, lr=0.001, mae_weight=0.5, select="std_mse", micro_batch=0)


def directory(root, ds, seed, axis):
    return root / f"time_{axis}" / f"{ds}_s{seed}"


def commands(root):
    """Print a serial Bash script. Do not start training or create directories."""
    print("set -eu")
    print("export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VA_SRI_WORKERS=0")
    for ds, seed in PAIRS:
        for axis in AXES:
            out = directory(root, ds, seed, axis)
            opts = dict(dataset=ds, seed=seed, second_axis=axis, epochs=SPECS[ds][0],
                        **COMMON, eval_test=True, device="cuda", out=out.as_posix())
            args = ["python", "-m", "scripts.va_sri.train"]
            for key, value in opts.items():
                args.append("--" + key.replace("_", "-"))
                if value is not True:
                    args.append(str(value))
            print(shlex.join(args))


def scores_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield (row["dataset"], int(row["seed"]), int(row["n_params"]),
                   int(row["test_targets"]), float(row["time_time_std_mse"]),
                   float(row["time_variable_std_mse"]))


def read_run(path, ds, seed, axis):
    epochs, params, targets = SPECS[ds]
    cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    result = json.loads((path / "result.json").read_text(encoding="utf-8"))
    settings = dict(COMMON, dataset=ds, seed=seed, init=None)
    expected_cfg = dict(settings, epochs=epochs, no_identity=False,
                        eval_test=True, max_train_windows=None)
    expected_result = dict(settings, epochs_run=epochs, identity=True, params=params)
    for obj, expected in ((cfg, expected_cfg), (result, expected_result)):
        # The original temporal runs used variant=time_time. Variable runs omitted it.
        legacy = "time" if obj.get("variant") == "time_time" else "variable"
        if obj.get("second_axis", legacy) != axis:
            raise ValueError(f"{path}: expected second_axis={axis}")
        for k, value in expected.items():
            if k not in obj or obj[k] != value:
                raise ValueError(f"{path}: expected {k}={value!r}, found {obj.get(k)!r}")
    if result["test"]["targets"] != targets:
        raise ValueError(f"{path}: wrong test target count")
    return float(result["test"]["std_mse"])


def scores_runs(root):
    for ds, seed in PAIRS:
        _, params, targets = SPECS[ds]
        tt, tv = [read_run(directory(root, ds, seed, axis), ds, seed, axis) for axis in AXES]
        yield ds, seed, params, targets, tt, tv


def summarize(rows):
    scores = {}
    for ds, seed, params, targets, tt, tv in rows:
        key = (ds, seed)
        if key not in PAIRS or key in scores:
            raise ValueError(f"unexpected or duplicate pair: {key}")
        if (params, targets) != SPECS[ds][1:]:
            raise ValueError(f"{key}: wrong parameter or target count")
        if not (math.isfinite(tt) and math.isfinite(tv) and tt > 0 and tv >= 0):
            raise ValueError(f"{key}: invalid standardized MSE")
        scores[key] = tt, tv
    missing = set(PAIRS) - scores.keys()
    if missing:
        raise ValueError(f"missing pairs: {sorted(missing)}")

    # Average within each dataset before taking the ratio of the two macro means.
    means = {ds: tuple(mean(scores[ds, s][i] for s in SEEDS) for i in (0, 1))
             for ds in SPECS}
    overall = tuple(mean(pair[i] for pair in means.values()) for i in (0, 1))
    return means, overall, sum(tv < tt for tt, tv in scores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--csv", type=Path, default=REFERENCE, help="paired scores (default: recorded runs)")
    src.add_argument("--commands", type=Path, metavar="DIR", help="print 30 training commands for DIR")
    src.add_argument("--runs", type=Path, metavar="DIR", help="read 30 completed runs under DIR")
    args = parser.parse_args()
    if args.commands is not None:
        commands(args.commands)
        return
    try:
        rows = scores_runs(args.runs) if args.runs is not None else scores_csv(args.csv)
        means, overall, wins = summarize(rows)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.error(str(exc))
    print("Standardized MSE for independent 24-step gaps")
    print(f"{'Dataset':<10} {'T+T':>10} {'T+V':>10} {'Reduction':>12}")
    for ds, (tt, tv) in [*means.items(), ("Overall", overall)]:
        print(f"{ds:<10} {tt:10.8f} {tv:10.8f} {1-tv/tt:12.2%}")
    print(f"T+V lower in {wins}/{len(PAIRS)} dataset/seed pairs.")


if __name__ == "__main__":
    main()
