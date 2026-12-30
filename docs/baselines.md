# Baseline settings for independent 24-step gaps

This guide describes the runs in Tables 1, 2 and A1–A3 of the VA-SRI manuscript. The repository provides the data loader, window masks and the [SAITS-blocksup example](../README.md#baseline-example). The additional baseline adapters are external to this release. The GitHub links identify upstream implementations on their main branches. Exact upstream commit IDs are unavailable, and default training commands may use different splits, masks or losses.

| Comparison | Seeds | Methods |
| --- | --- | --- |
| Table 1 | 42, 43, 44 | VA-SRI, adapted HELIX, T1, tuned ImputeFormer, SAITS-blocksup |
| Table 2 | 42 | VA-SRI and adapted HELIX from Table 1, CSDI, FADTI, both IR²-Net variants, LCR, AdaTIDER, CDRec and linear interpolation |
| Table A3 | 42 | HELIX with MAE, AdaTIDER with positive lags, alternate estimates from the same CSDI and FADTI draws as Table 2 |

## Match the data and masks

1. Use the [dataset snapshot and filenames](../README.md#data). Call [`load_splits`](../scripts/va_sri/data.py) before making windows. The first `int(0.7 * N)` records form the training set, the next `int(0.1 * N)` form the validation set and the rest form the test set. Standardize each variable with the training statistics.
2. Slide a 96-step window at stride one inside each split. For zero-based validation or test window `i`, initialize `numpy.random.RandomState(seed + i)`. Draw one start per variable in CSV column order with `randint(0, 73)`. Hide 24 consecutive steps starting there. For training epoch `e` (zero-based), use `seed + 1000003 * e + i`.
3. Use [`ImputationDataset`](../data/datasets.py) with `mask_mode="block"`, `block_len=24`, `block_shared=False` and `reproducible_epoch_mask=True`. Call `set_epoch(e)` before iterating over training windows. Each item returns `(x_cat, truth, target_mask, obs_mask)`. Split `x_cat` along the last dimension into zero-filled values and the input visibility mask. Pass only these two arrays to the predictor. The scoring mask is `target_mask`, which excludes originally missing entries.

Run this check from the repository root after placing `ETTh2.csv` in `data/`. It verifies the complete seed-42 test mask without training a model.

```bash
python - <<'PY'
import hashlib
import numpy as np
from data.datasets import ImputationDataset
from scripts.va_sri.data import load_splits

_, _, test, _ = load_splits("ETTh2")
windows = ImputationDataset(test, seq_len=96, mode="test", fixed_seed=42,
                            mask_mode="block", block_len=24, block_shared=False)
mask = np.stack([windows[i][2] for i in range(len(windows))]).astype(np.uint8)
assert mask.shape == (3389, 96, 7)
assert mask.sum() == 569352
assert hashlib.sha256(mask.tobytes()).hexdigest() == (
    "aa6206549f698607e9f6530d92e7e3689442f6262befe59d8566bc967fdd0301"
)
print("ETTh2 test mask matched")
PY
```

Expected test target counts per seed are 569,352 each for ETTh1 and ETTh2, 2,325,288 each for ETTm1 and ETTm2, and 5,264,280 for Weather. Sum squared or absolute errors across all masked targets and divide by their count. Average each dataset's scores over the indicated seeds, then average the five dataset means with equal weight.

## Neural baselines

The additional neural runs used Python 3.10.19, PyTorch 2.9.0 with CUDA 13.0, NumPy 2.2.6 and pandas 2.3.3. HELIX, ImputeFormer and CSDI used [PyPOTS 1.5](https://pypi.org/project/pypots/1.5/). The separate SAITS-blocksup example uses PyPOTS 0.4.1.

For the models below, use Adam at a constant learning rate with batches of 64 windows, gradient norm clipping at 1 and exponential weight averaging with decay 0.999. Train for 200 epochs on ETTh1 and ETTh2 and 100 on the other datasets. Select checkpoints using the averaged weights. HELIX and T1 used bfloat16 autocast. Accumulate gradients in groups of 32 windows for HELIX on ETT and 16 for HELIX, T1 and FADTI on Weather.

### Deterministic models (Table A1)

Evaluate standardized validation MSE after every epoch and keep the first minimum. Tune each row with seed 42 on ETTh2 and ETTm1 at learning rates 0.0003, 0.001 and 0.002. Divide each score by the best score for that row and dataset. Choose the rate with the smallest mean ratio across the two datasets and reuse it on all five datasets. For HELIX, repeat the ratio comparison between the two selected loss variants. MSE + MAE scored 1.00516 and MAE scored 1.00539.

| Model | Learning rate | Architecture and training loss |
| --- | ---: | --- |
| HELIX (adapted) | 0.001 | PyPOTS `_HELIX`, 2 layers, width 128, 4 heads, positional width 24, feature embedding width 12, dropout 0.1. Sum the observed reconstruction and hidden imputation losses with equal weights. Each loss is MSE + MAE. |
| HELIX (MAE) | 0.001 | Same architecture and weighting as adapted HELIX. Use MAE for both terms. |
| [T1](https://github.com/Oppenheimerdinger/T1/blob/main/models/T1.py) | 0.002 | Imputation mode, patch size 2, stride 1, 128 heads, blocks [2, 2], large kernels [71, 31], small kernel 5, downsampling ratio 2. Enable positional encoding and shared reconstruction heads. Disable mask embedding, SACA, SAN and FAN. Attention and path dropout 0.1. Use MSE + MAE on hidden targets. |
| ImputeFormer | 0.002 | PyPOTS `_ImputeFormer`, 3 layers, input, learnable and projection widths 32 each, feed-forward width 128, 4 temporal heads, dropout 0.1. Use MSE + MAE on hidden targets. Table C2 uses an earlier fixed configuration. |
| [IR²-Net](https://github.com/Hanwen-Hu/IR-Square-Net/blob/main/model/units.py) (obs.) | 0.001 | 1 layer, `use_irm=1`, dropout 0.05. Feed the first reconstruction into the second pass with the inverted mask. Sum both MSE terms on the originally visible inputs. |
| IR²-Net (block) | 0.002 | 2 layers, `use_irm=1`, dropout 0.05. Use MSE + MAE on hidden targets. Feed the completed window into the second pass with the inverted mask and add 0.1 times its MSE on visible inputs. |

### Conditional diffusion (Tables 2 and A3)

Use learning rate 0.001, 4 layers, 64 channels and 50 diffusion steps with a quadratic beta schedule from 0.0001 to 0.5. Time, feature and diffusion embedding widths are 128, 16 and 128. Evaluate denoising loss across all 50 steps at epoch 1 and every fifth epoch with validation noise seeded at `seed + 777`. Keep the checkpoint with the lowest validation denoising loss.

| Model | Implementation | Table 2 | Table A3 |
| --- | --- | --- | --- |
| CSDI | PyPOTS `_CSDI`, 4 heads | Mean | Lower median |
| [FADTI](https://github.com/RazeenLI/FADTI/blob/main/model/fadti/model.py) | 8 heads, `method="dft"`, `type_layer="attn"`, dataset key `ett` or `weather` | Lower median | Mean |

Condition on the shared input visibility mask. Generate 20 draws per window and compute both estimates from those draws, separately at each hidden entry. The lower median is the tenth smallest of the 20 values.

## Window-wise matrix methods (Table A2)

Fit each 96-step window independently using its visible entries. For validation, take indices `np.linspace(0, n_windows - 1, 600, dtype=int)` on each of ETTh2 and ETTm1 after generating the masks for seed 42. Apply the same mean-ratio selection rule as in Table A1 to the candidate grids in Table A2. Evaluate all test windows with the selected settings.

| Method | Candidates | Selected settings |
| --- | ---: | --- |
| [CDRec](https://github.com/eXascaleInfolab/ImputeGAP/blob/main/imputegap/wrapper/AlgoPython/CDRec/recoveryCDRec.py) | 4 | Rank 4, tolerance 0.00001, at most 50 iterations. Use a time-by-variable matrix with hidden entries set to NaN. Stop the decomposition step when the normalization vector has zero norm. |
| [LCR](https://github.com/xinychen/LCR) | 8 | Two-dimensional FFT implementation with reflective boundaries, 50 iterations, λ = 100, γ = 20, τ = 2 and η = 100λ. Use the visibility mask to identify observations, including true zeros. |
| [AdaTIDER](https://github.com/liuwj2000/TIDER/blob/main/adaTIDER.py) | 18 per lag set | Hidden width 4, 5 frequencies, seasonal order 3, Adam learning rate 0.05, 5,000 updates per window. Weights for factors, trend, autoregression and spatial penalty are 0.01, 0.1, 0.1 and 0.01. |

For AdaTIDER, fill gaps with the visible mean of each variable only for frequency estimation. Select and fit the lag sets 0–5 (Table 2) and 1–5 (Table A3) independently. Both selected the same hyperparameters.
