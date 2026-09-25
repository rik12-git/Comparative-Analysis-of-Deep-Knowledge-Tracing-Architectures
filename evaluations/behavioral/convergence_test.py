"""
Convergence Test (Section 3.2.4 of the paper)
===============================================
Tests whether the model's prediction converges to the expected value
when fed repeated identical interactions for 50 time steps.

Outputs:
  - Table 12: Convergence AUC at steps 5, 10, 50
  - Figure 5: Average model prediction along converging sequences
"""

import os
import sys
import gc
import torch
import numpy as np
import pandas as pd
from sklearn import metrics
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from behavioral_test_utils import (
    discover_models,
    load_trained_model,
    get_top_concepts,
    get_sequence_predictions,
    RESULTS_DIR,
    PLOTS_DIR,
    device,
)


def _create_convergence_sequences(num_c, n_steps=50, max_concepts=None):
    """
    Create virtual convergence sequences.

    For each concept c in [0, num_c):
      - All-correct sequence: (c, 1) repeated n_steps times
      - All-incorrect sequence: (c, 0) repeated n_steps times

    Returns list of (c_seq, r_seq, label) tuples.
    label is 1 for all-correct, 0 for all-incorrect.
    """
    if max_concepts is not None:
        concepts = list(range(min(num_c, max_concepts)))
    else:
        concepts = list(range(num_c))

    sequences = []
    for cid in concepts:
        # All correct
        c_seq = torch.full((n_steps,), cid, dtype=torch.long, device=device)
        r_seq = torch.ones(n_steps, dtype=torch.float, device=device)
        sequences.append((c_seq, r_seq, 1))

        # All incorrect
        c_seq = torch.full((n_steps,), cid, dtype=torch.long, device=device)
        r_seq = torch.zeros(n_steps, dtype=torch.float, device=device)
        sequences.append((c_seq, r_seq, 0))

    return sequences


def _compute_convergence_auc(preds_by_step, labels, step):
    """
    Compute AUC at a given step.
    preds_by_step: dict step_idx -> list of (prediction, true_label)
    """
    if step not in preds_by_step or len(preds_by_step[step]) == 0:
        return float("nan")

    y_true = np.array([p[1] for p in preds_by_step[step]])
    y_score = np.array([p[0] for p in preds_by_step[step]])

    if len(set(y_true)) < 2:
        return float("nan")

    try:
        return metrics.roc_auc_score(y_true, y_score)
    except Exception:
        return float("nan")


def run_convergence_test(n_steps=50, max_concepts=100):
    """Run the convergence test for all discovered models."""
    models_info = discover_models()
    all_results = []
    all_convergence_curves = {}

    for info in models_info:
        model_name = info["model_name"]
        dataset_name = info["dataset_name"]
        print(f"\n{'='*60}")
        print(f"Convergence Test: {model_name.upper()} on {dataset_name}")
        print(f"{'='*60}")

        try:
            model, data_config, full_data_config = load_trained_model(info)
        except Exception as e:
            print(f"  Skipping — load error: {e}")
            continue

        num_c = data_config.get("num_c", 123)

        # Create virtual convergence sequences
        sequences = _create_convergence_sequences(num_c, n_steps, max_concepts)
        print(f"  Created {len(sequences)} virtual sequences "
              f"({min(num_c, max_concepts)} concepts × 2 labels)")

        # Run model on each sequence
        preds_by_step = {}  # step -> list of (pred, true_label)
        avg_preds_correct = np.zeros(n_steps - 1)  # avg prediction for correct seqs
        avg_preds_incorrect = np.zeros(n_steps - 1)
        n_correct = 0
        n_incorrect = 0

        for idx, (c_seq, r_seq, label) in enumerate(sequences):
            if idx % 50 == 0 and idx > 0:
                print(f"  Processing sequence {idx}/{len(sequences)}...")

            preds = get_sequence_predictions(model, model_name, c_seq, r_seq)
            if len(preds) == 0:
                continue

            # Pad to n_steps-1 if needed
            actual_len = min(len(preds), n_steps - 1)

            for t in range(actual_len):
                preds_by_step.setdefault(t, [])
                preds_by_step[t].append((preds[t], label))

            if label == 1:
                avg_preds_correct[:actual_len] += preds[:actual_len]
                n_correct += 1
            else:
                avg_preds_incorrect[:actual_len] += preds[:actual_len]
                n_incorrect += 1

        if n_correct > 0:
            avg_preds_correct /= n_correct
        if n_incorrect > 0:
            avg_preds_incorrect /= n_incorrect

        # Compute AUC at steps 5, 10, 50
        # Note: step index in preds is 0-based, paper step 5 = index 4
        auc_5 = _compute_convergence_auc(preds_by_step, None, 4)
        auc_10 = _compute_convergence_auc(preds_by_step, None, 9)
        auc_50 = _compute_convergence_auc(preds_by_step, None, min(48, n_steps - 2))

        row = {
            "Model": model_name.upper(),
            "Dataset": dataset_name,
            "AUC@5": round(auc_5, 3) if not np.isnan(auc_5) else "NaN",
            "AUC@10": round(auc_10, 3) if not np.isnan(auc_10) else "NaN",
            "AUC@50": round(auc_50, 3) if not np.isnan(auc_50) else "NaN",
        }
        all_results.append(row)

        all_convergence_curves[model_name.upper()] = {
            "correct": avg_preds_correct,
            "incorrect": avg_preds_incorrect,
        }

        print(f"  AUC@5: {auc_5:.3f}, AUC@10: {auc_10:.3f}, AUC@50: {auc_50:.3f}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Save Table 12
    df = pd.DataFrame(all_results)
    print("\n\n=== Convergence Test AUC (Table 12) ===")
    print(df.to_string(index=False))

    csv_path = os.path.join(RESULTS_DIR, "convergence_test_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Figure 5
    if all_convergence_curves:
        _plot_convergence(all_convergence_curves, n_steps)

    return df


def _plot_convergence(convergence_curves, n_steps):
    """Plot Figure 5: average model prediction along converging sequences."""
    n_models = len(convergence_curves)
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    colors = plt.cm.tab10(np.linspace(0, 1, n_models))

    # All-correct case (top)
    ax = axes[0]
    for (model_label, curves), color in zip(convergence_curves.items(), colors):
        steps = np.arange(1, len(curves["correct"]) + 1)
        ax.plot(steps, curves["correct"], label=model_label, color=color, linewidth=2)

    ax.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="Target (1.0)")
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_title("Convergence: All-Correct Sequences", fontsize=12)
    ax.set_ylabel("Avg Model Prediction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(True, alpha=0.3)

    # All-incorrect case (bottom)
    ax = axes[1]
    for (model_label, curves), color in zip(convergence_curves.items(), colors):
        steps = np.arange(1, len(curves["incorrect"]) + 1)
        ax.plot(steps, curves["incorrect"], label=model_label, color=color, linewidth=2)

    ax.axhline(y=0.0, color="red", linestyle="--", alpha=0.5, label="Target (0.0)")
    ax.axhline(y=0.5, color="gray", linestyle=":", alpha=0.5)
    ax.set_title("Convergence: All-Incorrect Sequences", fontsize=12)
    ax.set_xlabel("Time Step")
    ax.set_ylabel("Avg Model Prediction")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=9, loc="upper right")
    ax.grid(True, alpha=0.3)

    fig.suptitle("Convergence Test: Average Model Prediction Along Converging Sequences",
                 fontsize=14, y=1.02)
    plt.tight_layout()

    fig_path = os.path.join(PLOTS_DIR, "convergence_plot.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure 5 saved to {fig_path}")


if __name__ == "__main__":
    run_convergence_test()
