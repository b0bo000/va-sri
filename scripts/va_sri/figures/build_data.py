"""Build the inputs for Figures 2 and 3 from local experiment summaries.

Run after generating new.json and infer_new.json:
    python -m scripts.va_sri.figures.build_data
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np


DEFAULT_RESULTS = Path("output/va_sri_dasfaa_nopt")
DATASETS = ("ETTh1", "ETTh2", "ETTm1", "ETTm2", "Weather")

# Each panel uses its own vertical scale. These are the displayed axis limits
# and tick intervals. All curves and printed errors come from the inference run.
PANEL_AXES = (
    (-0.348108, 1.261173, 0.5), (-0.002305, 1.032209, 0.2), (-0.413756, 1.309772, 0.5),
    (-0.348137, 1.261194, 0.5), (-0.036027, 1.094029, 0.5), (-0.426351, 1.479984, 0.5),
    (-0.831895, -0.450496, 0.1), (-1.402683, -0.444509, 0.2), (-1.602273, -1.172026, 0.1),
    (1.512383, 1.747514, 0.1), (0.200576, 1.853584, 0.5), (0.005369, 1.859139, 0.5),
)


def axis_ticks(lower, upper, step):
    return [round(i * step, 8) for i in range(math.ceil(lower / step), math.floor(upper / step) + 1)]


def example_panel(sample, index):
    time = sample["t"]
    first, last = sample["gap"]
    # Display the two observed boundary points alongside each imputation.
    segment = [i for i, t in enumerate(time) if first - 1 <= t <= last + 1]
    curves = {"truth": {"x": time, "y": sample["x"]}}
    model_series = {"skeleton": "s"}
    if index < 3:
        model_series.update({"SAITS-blocksup": "sa", "VA-SRI": "va"})
        errors = (("VA-SRI", "mse_va"), ("SAITS-blocksup", "mse_sa"))
        precision = ".3f"
    else:
        model_series.update({"without skeleton": "z", "VA-SRI": "f"})
        errors = (("VA-SRI", "mse_f"), ("without skeleton", "mse_z"))
        precision = ".2g"
    for label, key in model_series.items():
        curves[label] = {"x": [time[i] for i in segment], "y": [sample[key][i] for i in segment]}

    lower, upper, step = PANEL_AXES[index]
    observed = [value for series in curves.values() for value in series["y"]]
    if min(observed) < lower or max(observed) > upper:
        lower = min(lower, min(observed))
        upper = max(upper, max(observed))
        margin = 0.07 * (upper - lower)
        lower, upper = lower - margin, upper + margin
    xticks = axis_ticks(time[0], time[-1], 10 if index in (2, 5) else 20)
    yticks = axis_ticks(lower, upper, step)
    return {
        "gap": [first - 0.5, last + 0.5], "curves": curves,
        "xlim": [time[0], time[-1]], "ylim": [lower, upper],
        "xticks": xticks, "xticklabels": [f"{tick:g}" for tick in xticks],
        "yticks": yticks, "yticklabels": [f"{tick:g}" for tick in yticks],
        "key": [{"method": label, "value": format(sample[key], precision)} for label, key in errors],
    }


def figure2(inference):
    samples = []
    for group in ("example", "grid_ETTh2", "grid_ETTm1", "grid_Weather"):
        panels = inference[group]["panels"]
        if len(panels) != 3:
            raise ValueError(f"{group}: expected three percentile windows")
        samples.extend(panels)
    return {"panels": [example_panel(sample, i) for i, sample in enumerate(samples)]}


def mean_profile(gap, dataset, suffix, key="profile"):
    names = [f"ft_{dataset.lower()}_s{seed}_none_beta_g_{suffix}" for seed in (42, 43, 44)]
    return np.mean([gap[name][key] for name in names], axis=0)


def positions(values):
    return [{"pos": i, "value": float(value)} for i, value in enumerate(values, start=1)]


def figure3(summary, inference):
    bars = {}
    for panel, metric in (("a", "std_mse"), ("b", "mse")):
        bars[panel] = {}
        for dataset in DATASETS:
            entries = {}
            for length in ("12", "24", "48"):
                estimate = summary["fig3ab"][metric][dataset][length]
                if estimate is None:
                    raise ValueError(f"Incomplete paired runs for {dataset}, gap {length}, {metric}")
                entries[length] = {"value": estimate[0], "sd": estimate[1]}
            bars[panel][dataset] = entries
    gap = inference["gap"]
    curves = {
        "skeleton": positions(mean_profile(gap, "ETTh2", "final3", "skel_profile")),
        "w/o skel.": positions(mean_profile(gap, "ETTh2", "f3_e00")),
        "full": positions(mean_profile(gap, "ETTh2", "final3")),
    }
    reduction = {}
    for dataset in DATASETS:
        full = mean_profile(gap, dataset, "final3")
        absolute = mean_profile(gap, dataset, "f3_e00")
        reduction[dataset] = positions(100 * (1 - full / absolute))
    return {"bars": bars, "c": curves, "d": reduction}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS, help="Directory containing new.json and infer_new.json")
    parser.add_argument("--out", type=Path, help="Output directory; defaults to --results")
    args = parser.parse_args()
    output = args.out or args.results
    with (args.results / "infer_new.json").open(encoding="utf-8") as source:
        inference = json.load(source)
    with (args.results / "new.json").open(encoding="utf-8") as source:
        summary = json.load(source)
    figures = {"fig2_data_new.json": figure2(inference), "fig3_data_new.json": figure3(summary, inference)}
    output.mkdir(parents=True, exist_ok=True)
    for name, data in figures.items():
        path = output / name
        path.write_text(json.dumps(data, allow_nan=False), encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
