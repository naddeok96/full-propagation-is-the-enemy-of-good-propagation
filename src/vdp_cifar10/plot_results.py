"""Plot accuracy and uncertainty curves from FGSM SNR CSV output."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="results/fgsm_snr_results.csv")
    parser.add_argument("--out-dir", default="results/plots")
    return parser.parse_args()


def _attack_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df[df["requested_snr_db"] != "clean"].copy()
    out["requested_snr_db"] = out["requested_snr_db"].astype(float)
    return out.sort_values("requested_snr_db")


def plot_metric(df: pd.DataFrame, metric: str, ylabel: str, out_path: Path) -> None:
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    for name, group in df.groupby("checkpoint_name"):
        group = group.sort_values("requested_snr_db")
        ax.plot(group["requested_snr_db"], group[metric], marker="o", label=name)
    ax.set_xlabel("Requested FGSM SNR (dB); lower = stronger attack")
    ax.set_ylabel(ylabel)
    ax.invert_xaxis()
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.csv)
    attacks = _attack_rows(df)
    plot_metric(attacks, "accuracy", "Accuracy", out_dir / "accuracy_vs_snr.png")
    plot_metric(attacks, "avg_entropy", "Average predictive entropy", out_dir / "entropy_vs_snr.png")
    if attacks["avg_prob_variance"].notna().any():
        plot_metric(attacks, "avg_prob_variance", "Average predictive probability variance", out_dir / "prob_variance_vs_snr.png")
    if attacks["avg_logit_variance"].notna().any():
        plot_metric(attacks, "avg_logit_variance", "Average logit variance", out_dir / "logit_variance_vs_snr.png")
    print(f"Wrote plots to {out_dir}")


if __name__ == "__main__":
    main()
