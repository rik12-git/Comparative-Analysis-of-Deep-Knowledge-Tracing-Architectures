"""
Initial Knowledge State Test (Section 3.2.3 of the paper)
==========================================================
Tests whether the model's initial (prior) prediction for each concept
correlates with the concept's global difficulty (correctness rate).

Outputs:
  - Table 11: Spearman / Pearson correlation per model
  - Figure 4: Scatter plot of initial prediction vs. concept correctness rate
"""

import os
import sys
import gc
import torch
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from behavioral_test_utils import (
    discover_models,
    load_trained_model,
    get_full_concept_predictions,
    get_concept_prediction_at_step,
    compute_global_concept_correctness,
    compute_global_question_correctness,
    RESULTS_DIR,
    PLOTS_DIR,
    device,
)


def _get_initial_predictions(model, model_name, num_c):
    """
    Get the model's initial (prior) prediction for each concept.

    With no user-specific interaction history, we query the model
    with a minimal 2-step sequence: [concept_j, concept_j] and take
    the first prediction (which uses no prior context).

    Returns: dict concept_id -> initial prediction
    """
    initial_preds = {}

    if model_name in ["dkt", "dkt+", "atdkt"]:
        # These models output predictions for ALL concepts at each step.
        # Feed a dummy 2-step sequence and take the prediction at step 0.
        # The first prediction has no prior context (just the question embedding).
        dummy_c = torch.zeros(2, dtype=torch.long, device=device)
        dummy_r = torch.zeros(2, dtype=torch.float, device=device)

        full_preds = get_full_concept_predictions(
            model, model_name, dummy_c, dummy_r
        )
        if full_preds is not None and len(full_preds) > 0:
            # full_preds[0] = prediction at step 0 for all concepts
            for cid in range(num_c):
                initial_preds[cid] = float(full_preds[0, cid])
        return initial_preds

    # For other models (DKVMN, Deep_IRT, SAKT, KQN):
    # Feed a dummy history and query each concept
    for cid in range(num_c):
        try:
            # Create a minimal sequence: [dummy_concept, query_concept]
            dummy_c = torch.tensor([0, cid], dtype=torch.long, device=device)
            dummy_r = torch.tensor([0.0, 0.0], dtype=torch.float, device=device)

            preds = get_concept_prediction_at_step(
                model, model_name, dummy_c, dummy_r, cid
            )
            if len(preds) > 0:
                initial_preds[cid] = float(preds[0])
        except Exception:
            continue

    return initial_preds


def run_initial_ks_test():
    """Run the initial knowledge state test for all discovered models."""
    models_info = discover_models()
    all_results = []
    scatter_data = {}  # model_name -> (gc_rates, initial_preds)

    for info in models_info:
        model_name = info["model_name"]
        dataset_name = info["dataset_name"]
        print(f"\n{'='*60}")
        print(f"Initial KS Test: {model_name.upper()} on {dataset_name}")
        print(f"{'='*60}")

        try:
            model, data_config, full_data_config = load_trained_model(info)
        except Exception as e:
            print(f"  Skipping — load error: {e}")
            continue

        num_c = data_config.get("num_c", 123)

        # Compute global concept correctness rates
        gc_rates = compute_global_concept_correctness(data_config)
        print(f"  Global correctness computed for {len(gc_rates)} concepts")

        # Get initial predictions
        print(f"  Computing initial predictions for {num_c} concepts...")
        initial_preds = _get_initial_predictions(model, model_name, num_c)
        print(f"  Got initial predictions for {len(initial_preds)} concepts")

        # Find common concepts
        common = set(gc_rates.keys()) & set(initial_preds.keys())
        if len(common) < 5:
            print(f"  Too few common concepts ({len(common)}) — skipping")
            del model; gc.collect(); torch.cuda.empty_cache()
            continue

        # Sort by concept ID for consistent ordering
        common_sorted = sorted(common)
        gc_vals = np.array([gc_rates[c] for c in common_sorted])
        init_vals = np.array([initial_preds[c] for c in common_sorted])

        # Compute correlations
        spearman_r, spearman_p = stats.spearmanr(gc_vals, init_vals)
        pearson_r, pearson_p = stats.pearsonr(gc_vals, init_vals)

        row = {
            "Model": model_name.upper(),
            "Dataset": dataset_name,
            "Spearman Corr(%)": round(spearman_r * 100, 1),
            "Spearman p-value": f"{spearman_p:.2e}",
            "Pearson Corr(%)": round(pearson_r * 100, 1),
            "Pearson p-value": f"{pearson_p:.2e}",
            "N Concepts": len(common),
        }
        all_results.append(row)
        scatter_data[model_name.upper()] = (gc_vals, init_vals)

        print(f"  Spearman: {spearman_r*100:.1f}%, Pearson: {pearson_r*100:.1f}%")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Save table
    df = pd.DataFrame(all_results)
    print("\n\n=== Initial Knowledge State Test (Table 11) ===")
    print(df.to_string(index=False))

    csv_path = os.path.join(RESULTS_DIR, "initial_ks_test_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")

    # Scatter plot (Figure 4)
    if scatter_data:
        _plot_initial_ks_scatter(scatter_data)

    return df


def _plot_initial_ks_scatter(scatter_data):
    """Plot Figure 4: scatter of initial prediction vs. correctness rate."""
    n_models = len(scatter_data)
    cols = min(n_models, 4)
    rows = (n_models + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows), squeeze=False)

    for idx, (model_label, (gc_vals, init_vals)) in enumerate(scatter_data.items()):
        r, c = divmod(idx, cols)
        ax = axes[r][c]

        ax.scatter(gc_vals, init_vals, alpha=0.4, s=15, edgecolors="none")

        # Fit line
        if len(gc_vals) > 2:
            z = np.polyfit(gc_vals, init_vals, 1)
            p = np.poly1d(z)
            x_line = np.linspace(gc_vals.min(), gc_vals.max(), 100)
            ax.plot(x_line, p(x_line), "r--", alpha=0.7, linewidth=1.5)

        sp_r, _ = stats.spearmanr(gc_vals, init_vals)
        ax.set_title(f"{model_label} (ρ={sp_r:.2f})", fontsize=11)
        ax.set_xlabel("Global Correctness Rate")
        ax.set_ylabel("Initial Model Prediction")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.plot([0, 1], [0, 1], "k--", alpha=0.2)
        ax.grid(True, alpha=0.2)

    # Hide unused axes
    for idx in range(len(scatter_data), rows * cols):
        r, c = divmod(idx, cols)
        axes[r][c].set_visible(False)

    fig.suptitle("Initial Knowledge State Test: Model Prediction vs. Concept Difficulty",
                 fontsize=13, y=1.02)
    plt.tight_layout()

    fig_path = os.path.join(PLOTS_DIR, "initial_ks_scatter.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure 4 saved to {fig_path}")


if __name__ == "__main__":
    run_initial_ks_test()
