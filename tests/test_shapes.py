import torch

from vdp_cifar10.attacks import fgsm_snr_attack
from vdp_cifar10.models import build_model

TINY_KWARGS = {"head_hidden_dim": 8, "conv_channels": (4, 4, 8, 8, 8, 8)}


def test_model_output_shapes():
    x = torch.rand(2, 3, 32, 32)

    with torch.no_grad():
        regular = build_model("regular", **TINY_KWARGS)
        logits = regular(x)
        assert logits.shape == (2, 10)

        for model_type in ["vdp_full", "vdp_head"]:
            model = build_model(model_type, **TINY_KWARGS)
            out = model(x)
            assert set(out) == {"logits", "logit_var", "probs", "prob_var"}
            assert out["logits"].shape == (2, 10)
            assert out["logit_var"].shape == (2, 10)
            assert out["probs"].shape == (2, 10)
            assert out["prob_var"].shape == (2, 10)
            assert torch.isfinite(out["prob_var"]).all()
            assert model.kl_divergence().ndim == 0


def test_fgsm_snr_attack_shapes():
    x = torch.rand(2, 3, 32, 32)
    y = torch.tensor([0, 1])
    model = build_model("vdp_head", **TINY_KWARGS)
    x_adv, actual_snr = fgsm_snr_attack(model, x, y, snr_db=30.0, targeted=True, target_class=3)
    assert x_adv.shape == x.shape
    assert actual_snr.shape == (2,)
    assert (x_adv >= 0).all() and (x_adv <= 1).all()
