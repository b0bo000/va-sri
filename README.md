# Variable-Axis Skeleton-Residual Imputation for Block Missingness in Multivariate Time Series

VA-SRI fills each gap by linearly interpolating between its visible boundaries, then learns a correction to that estimate. The encoder applies attention along time and across variables. The final output preserves every visible value. The paper trains VA-SRI from random initialization on each dataset.

## Reproduce the attention-axis comparison (Table B4)

Run this command from the repository root with Python 3.10 or later. It uses the [15 paired test scores](results/axis_pairs.csv) and the Python standard library. It needs no GPU, datasets or checkpoints.

```bash
python -m scripts.va_sri.axis_ablation
```

Both encoders start each layer with temporal attention and retain the same local convolution across variables. Only the second attention block changes axis. With the visibility bias and variable-pair prior disabled in both arms, mean standardized MSE fell from **0.06613067** (T+T) to **0.04583212** (T+V), a **30.69%** reduction. T+V had lower MSE in all 15 pairs. The full model in Table 1 includes both bias terms and is reported separately.

- [Train the matched encoders and aggregate new runs](docs/axis_ablation.md)
- [Baseline configurations and mask check](docs/baselines.md)

## Environment

Run the commands below from the repository root. The experiments used Linux, Python 3.10.19, PyTorch 2.9.0 with CUDA 13.0, and an NVIDIA RTX 5090. The main model and both attention controls use `requirements-core.txt`. The SAITS, TimesNet and Crossformer baselines also need PyPOTS 0.4.1.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-core.txt
# Additional dependency for SAITS, TimesNet and Crossformer
python -m pip install pypots==0.4.1
```

TimeMixer++ and iTransformer use PyPOTS 1.5. To run those two baselines, create a second environment.

```bash
python3.10 -m venv .venv-pypots15
.venv-pypots15/bin/python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
.venv-pypots15/bin/python -m pip install -r requirements-core.txt pypots==1.5 transformers==4.39.3
```

## Data

Download the CSV files you plan to use and place them directly in the repository's `data/` directory. The ETTh2 example below needs only `data/ETTh2.csv`. The table gives the paths in the exact dataset snapshot used in the paper. [Time-Series-Library dataset snapshot](https://huggingface.co/datasets/thuml/Time-Series-Library/tree/2b66e59ee19dac8f6f19fb5d4997f289fdfea357)

| Dataset | Path in snapshot | Local filename |
| --- | --- | --- |
| ETTh1, ETTh2, ETTm1, ETTm2 | `ETT-small/<dataset>.csv` | `ETTh1.csv`, `ETTh2.csv`, `ETTm1.csv`, `ETTm2.csv` |
| Weather | `weather/weather.csv` | `weather.csv` |
| Electricity | `electricity/electricity.csv` | `electricity.csv` |

The loader fits the scaler on the training split. It constructs length-96 windows at stride one within the chronological 70% / 10% / 20% splits. The main comparison hides a contiguous 24-step block independently in each variable. Training masks change each epoch. Validation and test masks are fixed for a given seed.

## Reproduce one VA-SRI run

This command reproduces the settings of the ETTh2 run with seed 42. Training uses standardized masked MSE plus 0.5 times masked MAE, tracks an exponential moving average of the weights, and selects the epoch with the lowest standardized validation MSE.

```bash
python -m scripts.va_sri.train \
    --dataset ETTh2 --seed 42 --vga beta_g \
    --epochs 200 --patience 0 --ema 0.999 --lr 1e-3 \
    --unweighted --mae-weight 0.5 --select std_mse \
    --mask-mode block --block-len 24 --eval-test \
    --out experiments/va_sri/runs/ft_etth2_s42_none_beta_g_final3
```

The output directory contains `config.json`, `epochs.jsonl`, `best.pt` and `result.json`. In the recorded ETTh2 run, `test.std_mse` was **0.025800**, `test.mse` was **1.884055** on the original scale, and `test.targets` was **569,352**.

## VA-SRI results in the manuscript

### Main and extended comparisons (Tables 1 and 2)

**Table 1** compares deterministic methods over seeds 42, 43 and 44. **Table 2** extends the comparison to additional methods using seed 42 alone. Its VA-SRI row reuses the seed 42 runs from Table 1. Both tables use independent 24-step gaps in 96-step windows.

| Table | Seeds | Standardized error | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather | Mean |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42–44 | MSE | 0.10646 | 0.02558 | 0.04046 | 0.01245 | 0.04376 | 0.04574 |
| 1 | 42–44 | MAE | 0.18486 | 0.10365 | 0.11733 | 0.06765 | 0.06274 | 0.10725 |
| 2 | 42 | MSE | 0.10575 | 0.02580 | 0.04044 | 0.01233 | 0.04462 | 0.04579 |
| 2 | 42 | MAE | 0.18428 | 0.10341 | 0.11728 | 0.06767 | 0.06503 | 0.10753 |

Use a separate output directory for each dataset and seed. Train for 200 epochs on ETTh1 and ETTh2 and 100 on ETTm1, ETTm2 and Weather. For each dataset, average `test.std_mse` and `test.std_mae` from `result.json` over the indicated seeds. The last column is the unweighted mean of the five dataset values, computed before rounding.

### Archived five-seed comparison (Appendix C, Table C2)

Table C2 includes two additional VA-SRI runs per dataset (seeds 45 and 46). For example, the standardized MSE on ETTh1 is 0.10646 over three seeds in Table 1 and 0.104464 over five seeds here. The values below retain six decimal places. Table C2 rounds them for display.

| Scale | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standardized | 0.104464 | 0.025854 | 0.040701 | 0.012423 | 0.043550 |
| Original | 1.436206 | 1.860053 | 0.536532 | 0.688310 | 419.888032 |

Baseline settings can also differ between tables. For example, ImputeFormer uses a fixed configuration in Table C2 and a tuned learning rate in Table 1.

### Baseline example

The following command runs SAITS-blocksup on ETTh2 with seed 42 in the PyPOTS 0.4.1 environment. It uses the MSE+MAE loss from Table 1 and row (a) of SAITS-blocksup in Table C2. For the MAE-only variant in row (b) of Table C2, omit `--mse_mae_loss` and choose a separate checkpoint path.

```bash
mkdir -p experiments/va_sri/final/saits_ckpt_etth2_s42
python run_saits_block_supervised.py \
    --root_path ./data --data_path ETTh2.csv --seed 42 \
    --seq_len 96 --mask_mode block --block_len 24 --reproducible_epoch_mask \
    --batch_size 64 --lr 1e-3 --epochs 200 --patience 200 \
    --select_std --ema_decay 0.999 --mse_mae_loss \
    --save_path experiments/va_sri/final/saits_ckpt_etth2_s42/best.pt
```

## Experiment manifests and figures

Generate the recorded job lists for the scratch-trained model with the main environment. Each manifest in `experiments/va_sri/` contains a `name`, the command argument list (`cmd`), and the expected output path (`done`) for every run.

```bash
python -m scripts.va_sri.make_jobs phase28
python -m scripts.va_sri.make_jobs phase29
```

Phase 28 covers the validation sweep and earlier controls. In the archived 0.0003 learning-rate, MSE-only arm, checkpoint selection used original-scale validation MSE and included seed 44. The tuning table uses the standardized validation scores for seeds 42 and 43 from those checkpoints. The other five tuning arms selected checkpoints on standardized validation MSE.

Phase 29 lists the VA-SRI runs for Tables 1, 2 and C2 as `ft_<dataset>_s<seed>_none_beta_g_final3` (lowercase dataset name). Select the five datasets and seeds shown above for the table of interest. The manifest also includes Electricity, MSE-only controls, gap-length and mask-pattern experiments, and ablations. The example below runs the ETTh1 job for seed 42 from the repository root.

```bash
python - <<'PY'
import json
import subprocess
from pathlib import Path

jobs = json.loads(Path("experiments/va_sri/phase29_jobs.json").read_text())
job = next(item for item in jobs if item["name"] == "ft_etth1_s42_none_beta_g_final3")
if not Path(job["done"]).exists():
    subprocess.run(job["cmd"], check=True)
PY
```

To generate the TimeMixer++ and iTransformer commands, select the PyPOTS 1.5 interpreter. Phase 26 contains the validation sweep. Phase 27 uses the selected learning rates (0.0003 for TimeMixer++ and 0.001 for iTransformer) across five datasets and five seeds.

```bash
export PYPOTS15_PYTHON="$PWD/.venv-pypots15/bin/python"
python -m scripts.va_sri.make_jobs phase26
python -m scripts.va_sri.make_jobs phase27
```

### Archived tables and plots

The commands below aggregate the archived results and draw the example windows and gap profiles from an earlier manuscript. The filenames `Fig2.pdf` and `Fig3.pdf` follow the earlier numbering. In the revised manuscript, Figure 2 shows the architecture and Figure 3 compares imputed trajectories using seed 43.

The inference step reads trained checkpoints. A missing seed leaves the corresponding aggregate cell marked `--`. The ImputeFormer, BRITS-strict, M-RNN-strict and GP-VAE-strict rows use the original frozen comparison table when it is available.

```bash
python -m scripts.va_sri.linear_baseline
python -m scripts.va_sri.residual_energy
python -m scripts.va_sri.dasfaa_nopt new
python -m scripts.va_sri.dasfaa_nopt_infer
python -m scripts.va_sri.figures.build_data
result_dir=output/va_sri_dasfaa_nopt
python -m scripts.va_sri.figures.draw_fig2 "$result_dir/fig2_data_new.json" "$result_dir/Fig2.pdf"
python -m scripts.va_sri.figures.draw_fig3 "$result_dir/fig3_data_new.json" "$result_dir/Fig3.pdf"
```

The plotting commands use LaTeX and Latin Modern for the paper fonts. Add `--no-tex` to either drawing command to use Matplotlib fonts.
