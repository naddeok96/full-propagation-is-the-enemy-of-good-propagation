.PHONY: install test train-regular train-vdp-full train-vdp-head eval plot

install:
	pip install -e .

test:
	python -m pytest -q tests

train-regular:
	python -m vdp_cifar10.train --model-type regular --run-name regular_cnn --download

train-vdp-full:
	python -m vdp_cifar10.train --model-type vdp_full --run-name vdp_full_cnn --download --nll-weight 0.01 --kl-weight 1.0

train-vdp-head:
	python -m vdp_cifar10.train --model-type vdp_head --run-name vdp_head_only_cnn --download --nll-weight 0.01 --kl-weight 1.0

eval:
	python -m vdp_cifar10.eval_attack_snr --targeted --target-class 3 --snr-db 40 35 30 25 20 15 --checkpoints regular=runs/regular_cnn/checkpoints/best.pt vdp_full=runs/vdp_full_cnn/checkpoints/best.pt vdp_head=runs/vdp_head_only_cnn/checkpoints/best.pt

plot:
	python -m vdp_cifar10.plot_results --csv results/fgsm_snr_results.csv --out-dir results/plots
