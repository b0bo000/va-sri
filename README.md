# Variable-Axis Skeleton-Residual Imputation for Block Missingness in Multivariate Time Series

VA-SRI fills each gap by linearly interpolating between its visible boundaries, then learns a correction to that estimate. The encoder applies attention along time and across variables. The final output preserves every visible value. The paper trains VA-SRI from random initialization on each dataset.

## Environment

Run the commands below from the repository root. The experiments used Linux, Python 3.10.19, PyTorch 2.9.0 with CUDA 13.0, and an NVIDIA RTX 5090. The main model needs the packages in `requirements-core.txt`. For VA-SRI and the SAITS, TimesNet and Crossformer baselines, install the main environment with PyPOTS 0.4.1.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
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

### Main comparison

Repeat the run with seeds 42–46 and a separate output directory for each dataset and seed. Use 200 epochs for ETTh1 and ETTh2 and 100 for ETTm1, ETTm2 and Weather. The table gives the five-seed mean masked MSE from the recorded VA-SRI test runs.

| Scale | ETTh1 | ETTh2 | ETTm1 | ETTm2 | Weather |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standardized | 0.104464 | 0.025854 | 0.040701 | 0.012423 | 0.043550 |
| Original | 1.436206 | 1.860053 | 0.536532 | 0.688310 | 419.888032 |

To run the main SAITS-blocksup comparison for the same ETTh2 seed, use the PyPOTS 0.4.1 environment. The paper also reports a separate SAITS MAE-only row, obtained by omitting `--mse_mae_loss` and selecting a separate checkpoint path. The MSE+MAE checkpoint saved here is also an input to Figure 2.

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

Phase 28 covers the validation sweep and earlier controls. In the archived 0.0003 learning-rate, MSE-only arm, checkpoint selection used original-scale validation MSE and included seed 44. The tuning table uses the standardized validation scores for seeds 42 and 43 from those checkpoints. The other five tuning arms selected checkpoints on standardized validation MSE. Phase 29 contains the five-seed main comparison, the Electricity runs, the MSE-only comparison, gap-length and mask-pattern experiments, and ablations. To reproduce one manifest entry with its recorded settings, run its `cmd` from the repository root. The following example runs the ETTh1 main comparison for seed 42.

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

With the relevant run outputs in place, aggregate the tables and build the data for Figures 2 and 3. The inference step reads trained checkpoints for the example windows and gap profiles. A missing seed leaves the corresponding aggregate cell marked `--`. The ImputeFormer, BRITS-strict, M-RNN-strict and GP-VAE-strict rows use the original frozen comparison table when it is available.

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
