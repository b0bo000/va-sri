# Matched attention blocks in Table B4

## Recalculate the result from recorded scores

From the repository root, run:

```bash
python -m scripts.va_sri.axis_ablation
```

Each row of [axis_pairs.csv](../results/axis_pairs.csv) contains the dataset, seed, imputation parameter count per model, number of masked test targets per model and the two standardized test MSEs. The scores come from the original test evaluations at the selected checkpoints. Table B4 uses these whole-gap scores. Position-wise profiles in Figure 4 were evaluated separately.

| Dataset | T+T | T+V | Reduction |
| --- | ---: | ---: | ---: |
| ETTh1 | 0.14172 | 0.10572 | 25.40% |
| ETTh2 | 0.04063 | 0.02586 | 36.35% |
| ETTm1 | 0.07568 | 0.04043 | 46.58% |
| ETTm2 | 0.02461 | 0.01251 | 49.19% |
| Weather | 0.04801 | 0.04464 | 7.01% |
| Mean | 0.06613 | 0.04583 | 30.69% |

Average the three seed scores within each dataset, then give the five datasets equal weight. The last reduction is `100 * (1 - mean_TV / mean_TT)`, computed before rounding. Averaging individual percentage reductions gives a different statistic. To check a separate CSV with the same columns, use `--csv PATH`.

## Train a single pair

Use the [core environment](../README.md#environment) and [dataset snapshot](../README.md#data). This Bash example trains ETTh2 twice with seed 42. It needs only `data/ETTh2.csv` and one CUDA device. Use a fresh output directory for each comparison.

```bash
set -eu
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 VA_SRI_WORKERS=0
for axis in time variable; do
    python -m scripts.va_sri.train \
        --dataset ETTh2 --seed 42 --second-axis "$axis" --vga off \
        --epochs 200 --patience 0 --schedule const --ema 0.999 \
        --mask-mode block --block-len 24 --input-fill skeleton --output residual \
        --unweighted --lr 0.001 --mae-weight 0.5 --select std_mse --eval-test \
        --out "experiments/one_pair/time_${axis}/ETTh2_s42"
done
```

| Setting | Second block | Visibility bias and pair prior |
| --- | --- | --- |
| `--second-axis time --vga off` | Across patches of one variable (T+T) | Both disabled |
| `--second-axis variable --vga off` | Across variables in one patch (T+V) | Both disabled |
| `--second-axis variable --vga beta_g` | Across variables in one patch (Table 1 model) | Both enabled |

Omitting `--second-axis` selects `variable`, including when `--vga off` is specified. T+T uses the same three pairs of attention blocks, variable identities, skeleton, decoder and local refinement module as T+V. The switch takes effect after model construction to preserve initialization. Both arms have 205,592 imputation parameters on ETT and 210,044 on Weather, excluding the unused projection head.

The two models have identical weight shapes. Keep `config.json` and `best.pt` together. New runs store `second_axis` in both files and in `result.json`. The loader also recognizes earlier temporal controls tagged `variant=time_time`. Older runs without either field use the original variable-axis path.

## Reproduce all 15 pairs

The following command **prints** a Bash script for 30 runs. It does not launch training. Use a fresh directory distinct from the single-pair example.

```bash
python -m scripts.va_sri.axis_ablation --commands experiments/table_b4 > table_b4.sh
```

Review the script before running it. It trains one model at a time, with 200 epochs on ETTh1 and ETTh2 and 100 on ETTm1, ETTm2 and Weather. Dates are split chronologically before windowing. Each seed (42, 43, 44) fixes the same training order and mask protocol for both arms. The 96-step windows have independent 24-step gaps. Each run selects the first epoch with minimum standardized validation MSE using EMA weights and evaluates it on the test split.

```bash
bash table_b4.sh
python -m scripts.va_sri.axis_ablation --runs experiments/table_b4
```

The reader expects `time_time/<dataset>_s<seed>/` and `time_variable/<dataset>_s<seed>/` under the specified directory. It checks the recorded settings, epochs, parameter and target counts, and requires every pair. It reads each run's `test.std_mse` directly. New evaluations may vary with hardware and library versions.

## CPU checks

With the core dependencies installed, run the following tests without downloading any datasets:

```bash
python -m unittest discover -s tests -p 'test_axis.py' -v
```

The tests check paired initialization, second-block input shapes, gradients, visible-value preservation, checkpoint loading and the recorded aggregate. For a data-dependent mask check, see [baseline settings](baselines.md#match-the-data-and-masks).
