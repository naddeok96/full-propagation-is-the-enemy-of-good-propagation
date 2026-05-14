# CIFAR-10 Variance-Only VDP CNN Experiment

This repository trains and evaluates three CIFAR-10 classifiers:

1. **Regular CNN**: deterministic convolutional and fully connected layers.
2. **VDP-CNN** (`vdp_full`): all convolutional and fully connected layers are variance-only VDP layers.
3. **VDP-Head-Only-CNN** (`vdp_head`): the convolutional feature extractor is deterministic and only the fully connected decision head is variance-only VDP.

After training, the evaluation script runs FGSM attacks at six requested SNR levels and records accuracy plus uncertainty statistics as the attack gets stronger.

The implementation is intentionally variance-only: it propagates a mean tensor and a diagonal variance tensor, not a full covariance matrix. This keeps CIFAR-10 CNN experiments practical while still testing the key question: does propagating uncertainty through the entire CNN behave differently from only propagating uncertainty through the classifier head?

## Repository layout

```text
.
├── configs/
│   └── cifar10_default.env
├── scripts/
│   ├── run_all.sh
│   └── smoke_test.sh
├── src/vdp_cifar10/
│   ├── attacks.py          # SNR-calibrated FGSM
│   ├── data.py             # CIFAR-10 loaders
│   ├── eval_attack_snr.py  # attack sweep evaluation
│   ├── losses.py           # CE + Gaussian NLL + KL
│   ├── metrics.py          # accuracy, entropy, variance metrics
│   ├── models.py           # regular, full VDP, head-only VDP CNNs
│   ├── plot_results.py     # result plots
│   ├── train.py            # training entrypoint
│   └── vdp_layers.py       # variance-only VDP layers
└── tests/
    └── test_shapes.py
```

## Install

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e .
```

Install a PyTorch/torchvision build that matches your machine. For CUDA, use the install command from the PyTorch website for your CUDA version, then run `pip install -e .`.

## Quick smoke test

```bash
bash scripts/smoke_test.sh
```

The smoke test uses random tensors only; it does not download CIFAR-10.

## Run the full experiment

```bash
bash scripts/run_all.sh
```

You can override defaults from the shell:

```bash
EPOCHS=250 BATCH_SIZE=50 SNR_LEVELS="45 40 35 30 25 20" bash scripts/run_all.sh
```

The default targeted FGSM class is CIFAR-10 class `3`, which is `cat`.

## Manual commands

Train each model:

```bash
python -m vdp_cifar10.train --model-type regular  --run-name regular_cnn       --download --epochs 100
python -m vdp_cifar10.train --model-type vdp_full --run-name vdp_full_cnn      --download --epochs 100 --nll-weight 0.01 --kl-weight 1.0
python -m vdp_cifar10.train --model-type vdp_head --run-name vdp_head_only_cnn --download --epochs 100 --nll-weight 0.01 --kl-weight 1.0
```

Evaluate targeted FGSM at six SNR levels:

```bash
python -m vdp_cifar10.eval_attack_snr \
  --targeted \
  --target-class 3 \
  --snr-db 40 35 30 25 20 15 \
  --out-csv results/fgsm_snr_results.csv \
  --checkpoints \
    regular=runs/regular_cnn/checkpoints/best.pt \
    vdp_full=runs/vdp_full_cnn/checkpoints/best.pt \
    vdp_head=runs/vdp_head_only_cnn/checkpoints/best.pt
```

Plot curves:

```bash
python -m vdp_cifar10.plot_results --csv results/fgsm_snr_results.csv --out-dir results/plots
```

## Output CSV columns

`eval_attack_snr.py` writes one clean row and one row per SNR level per checkpoint. Important columns:

- `accuracy`: classification accuracy on clean or attacked CIFAR-10 test images.
- `avg_entropy`: average predictive entropy from softmax probabilities. This is available for all models.
- `avg_prob_variance`: average sum of propagated probability variances. This is available for VDP models.
- `avg_logit_variance`: average propagated logit variance. This is available for VDP models.
- `delta_avg_prob_variance_vs_clean`: change in propagated uncertainty relative to clean evaluation.
- `actual_snr_db`: actual SNR after pixel clipping.

For the regular CNN, variance columns are `NaN` because it does not propagate variance. Use `avg_entropy` for a deterministic uncertainty proxy.

## Variance-only propagation details

For an input random variable `X` and weight random variable `W`, both independent with diagonal variance,

```text
Var[XW] = Var[X] Var[W] + Var[X] E[W]^2 + E[X]^2 Var[W]
```

The VDP convolution and linear layers apply this identity over all summed terms. Elementwise activations use a first-order approximation:

```text
mu_out  = activation(mu_in)
var_out = var_in * activation'(mu_in)^2
```

Max pooling uses the argmax selected by the mean tensor and gathers the variance at that same location.

The VDP training objective is:

```text
cross_entropy(logits, y)
+ nll_weight * diagonal_gaussian_nll(one_hot(y), softmax_mean, softmax_variance)
+ kl_weight * KL(q(weights) || N(0, prior_std^2)) / train_set_size
```

Defaults keep cross entropy as the dominant term. Increase or decrease `--nll-weight` and `--kl-weight` for ablations.

## Model architecture

All three models use the same CIFAR-10 CNN skeleton:

```text
Conv 3x3 3 -> 32, ELU
Conv 3x3 32 -> 32, ELU, MaxPool 2x2
Conv 3x3 32 -> 64, ELU
Conv 3x3 64 -> 64, ELU, MaxPool 2x2
Conv 3x3 64 -> 128, ELU
Conv 3x3 128 -> 128, ELU, MaxPool 2x2
Flatten
FC 2048 -> 256, ELU
FC 256 -> 10
```

The paper's CIFAR-10 experiment uses the same six convolution channel progression, ELU activations, and max-pooling pattern, but the code here uses a two-layer fully connected decision head so that the head-only comparison is meaningful.

## Notes and recommended ablations

- Use at least three random seeds for final reporting.
- Keep the SNR list fixed across all models.
- Report both `avg_prob_variance` and `avg_logit_variance`; the former is closer to predictive uncertainty, while the latter is less affected by softmax saturation.
- The attack is generated independently for each model using that model's gradients. That makes it a white-box FGSM evaluation.
