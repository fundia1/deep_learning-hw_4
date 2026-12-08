"""Toy AES 보고서용 결과 그래프를 생성한다.

실행:
    python plot_results.py

생성 위치:
    runs/plots/*.png
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# experiment.py의 Validation 후보 비교 결과
VAL_CANDIDATES = {
    "expression_2": {
        "hand": 0.0645,
        "char": 0.4799,
        "word": 0.3799,
        "char+hand": 0.4996,
        "word+hand": 0.3960,
        "numpy_mlp_hand": 0.1816,
    },
    "content_2": {
        "hand": 0.1123,
        "char": 0.2558,
        "word": 0.2250,
        "char+hand": 0.2936,
        "word+hand": 0.2966,
        "numpy_mlp_hand": 0.1544,
    },
}

# README와 baseline.py의 Test 결과
TEST_QWK = {
    "constant": {
        "expression_2": {"all": 0.000, "seen": 0.000, "unseen": 0.000},
        "content_2": {"all": 0.000, "seen": 0.000, "unseen": 0.000},
    },
    "surface": {
        "expression_2": {"all": 0.039, "seen": 0.042, "unseen": 0.008},
        "content_2": {"all": 0.002, "seen": 0.001, "unseen": 0.003},
    },
    "tfidf": {
        "expression_2": {"all": 0.481, "seen": 0.504, "unseen": 0.288},
        "content_2": {"all": 0.254, "seen": 0.273, "unseen": 0.061},
    },
    "selected": {
        "expression_2": {"all": 0.504, "seen": 0.520, "unseen": 0.365},
        "content_2": {"all": 0.299, "seen": 0.316, "unseen": 0.127},
    },
    "human": {
        "expression_2": {"all": 0.945, "seen": 0.949, "unseen": 0.915},
        "content_2": {"all": 0.575, "seen": 0.577, "unseen": 0.550},
    },
}

TEST_MSE = {
    "constant": {
        "expression_2": {"all": 1.181, "seen": 1.187, "unseen": 1.133},
        "content_2": {"all": 0.682, "seen": 0.687, "unseen": 0.641},
    },
    "surface": {
        "expression_2": {"all": 1.140, "seen": 1.144, "unseen": 1.107},
        "content_2": {"all": 0.661, "seen": 0.667, "unseen": 0.612},
    },
    "tfidf": {
        "expression_2": {"all": 0.714, "seen": 0.694, "unseen": 0.871},
        "content_2": {"all": 0.541, "seen": 0.521, "unseen": 0.700},
    },
    "selected": {
        "expression_2": {"all": 0.702, "seen": 0.683, "unseen": 0.858},
        "content_2": {"all": 0.516, "seen": 0.506, "unseen": 0.599},
    },
}

SELECTED_QWK_CI = {
    "expression_2": {
        "all": (0.504, 0.482, 0.524),
        "seen": (0.520, 0.497, 0.540),
        "unseen": (0.365, 0.300, 0.430),
    },
    "content_2": {
        "all": (0.299, 0.278, 0.321),
        "seen": (0.316, 0.294, 0.338),
        "unseen": (0.127, 0.061, 0.195),
    },
}


def add_value_labels(ax, bars, fmt="%.3f"):
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            fmt % height,
            ha="center",
            va="bottom",
            fontsize=9,
        )


def plot_validation_qwk(output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax, trait, title in (
        (axes[0], "expression_2", "Expression (grammar appropriateness)"),
        (axes[1], "content_2", "Content (explanation concreteness)"),
    ):
        candidates = VAL_CANDIDATES[trait]
        names = list(candidates)
        values = [candidates[name] for name in names]

        bars = ax.bar(names, values, color="#4C78A8")
        add_value_labels(ax, bars)
        ax.set_title(title)
        ax.set_ylabel("Validation QWK")
        ax.set_ylim(0, max(values) * 1.25)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Validation Candidate Comparison", fontsize=14)
    fig.savefig(output_dir / "1_validation_qwk.png", dpi=200)
    plt.close(fig)


def plot_test_qwk(output_dir: Path) -> None:
    models = ["constant", "surface", "tfidf", "selected", "human"]
    traits = ["expression_2", "content_2"]
    x = np.arange(len(models))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), constrained_layout=True)

    for ax, trait, title in (
        (axes[0], "expression_2", "Expression: Test all QWK"),
        (axes[1], "content_2", "Content: Test all QWK"),
    ):
        values = [TEST_QWK[model][trait]["all"] for model in models]
        bars = ax.bar(
            x,
            values,
            width=0.68,
            color=["#A0A0A0", "#8C9DB1", "#4C78A8", "#F58518", "#54A24B"],
        )
        add_value_labels(ax, bars)
        ax.set_xticks(x)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("QWK")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Test All: Baselines, Selected Model, and Human Upper Bound", fontsize=14
    )
    fig.savefig(output_dir / "2_test_all_qwk.png", dpi=200)
    plt.close(fig)


def plot_seen_unseen(output_dir: Path) -> None:
    subsets = ["seen", "unseen"]
    x = np.arange(len(subsets))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax, trait, title in (
        (axes[0], "expression_2", "Expression"),
        (axes[1], "content_2", "Content"),
    ):
        model_values = [TEST_QWK["selected"][trait][subset] for subset in subsets]
        lohi = SELECTED_QWK_CI[trait]
        ci_lower = [model_values[i] - lohi[subsets[i]][1] for i in range(len(subsets))]
        ci_upper = [lohi[subsets[i]][2] - model_values[i] for i in range(len(subsets))]

        bars = ax.bar(
            x,
            model_values,
            yerr=[ci_lower, ci_upper],
            capsize=6,
            width=0.58,
            color=["#4C78A8", "#F58518"],
        )
        add_value_labels(ax, bars)
        ax.set_xticks(x)
        ax.set_xticklabels(["Seen", "Unseen"])
        ax.set_ylim(0, max(model_values) * 1.55)
        ax.set_ylabel("Test QWK")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Selected Model: Seen vs Unseen (95% Bootstrap CI)", fontsize=14)
    fig.savefig(output_dir / "3_seen_unseen_qwk.png", dpi=200)
    plt.close(fig)


def plot_mse(output_dir: Path) -> None:
    models = ["constant", "surface", "tfidf", "selected"]
    subsets = ["all", "seen", "unseen"]
    x = np.arange(len(subsets))
    width = 0.19

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)

    for ax, trait, title in (
        (axes[0], "expression_2", "Expression MSE"),
        (axes[1], "content_2", "Content MSE"),
    ):
        for i, model in enumerate(models):
            values = [TEST_MSE[model][trait][subset] for subset in subsets]
            bars = ax.bar(x + (i - 1.5) * width, values, width, label=model)

        ax.set_xticks(x)
        ax.set_xticklabels(["All", "Seen", "Unseen"])
        ax.set_ylabel("MSE (lower is better)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8)

    fig.suptitle("Test MSE Comparison", fontsize=14)
    fig.savefig(output_dir / "4_test_mse.png", dpi=200)
    plt.close(fig)


def main() -> None:
    output_dir = Path("runs/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_validation_qwk(output_dir)
    plot_test_qwk(output_dir)
    plot_seen_unseen(output_dir)
    plot_mse(output_dir)

    print("Graphs saved to:")
    for path in sorted(output_dir.glob("*.png")):
        print(f"  {path}")


if __name__ == "__main__":
    main()
