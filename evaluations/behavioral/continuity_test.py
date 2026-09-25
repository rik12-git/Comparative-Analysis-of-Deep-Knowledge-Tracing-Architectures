"""
Continuity Test (Section 3.2.2 of the paper)
=============================================
Tests whether the knowledge state evolves continuously along the
interaction sequence.

Outputs:
  - Table 9:  Average / Maximum student score change per single time step
  - Table 10: Average student score total change / range over 100 interactions
  - Figure 3: Average change in KS along time steps
"""

import os
import sys
import gc
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from behavioral_test_utils import (
    discover_models,
    load_trained_model,
    get_validation_loader,
    get_full_concept_predictions,
    get_concept_prediction_at_step,
    extract_sequences_from_batch,
    get_top_concepts,
    RESULTS_DIR,
    PLOTS_DIR,
    device,
)


def _compute_ks_scores(model, model_name, c_seq, r_seq, q_seq, num_c,
                       probe_concepts=None, max_steps=100):
    """
    Compute Knowledge State score at each time step.

    For DKT/DKT+/ATDKT: average over all num_c concept predictions.
    For other models: average predictions over a set of probe concepts.

    Returns: 1-D array of KS scores, one per step (up to max_steps).
    """
    L = min(len(c_seq), max_steps + 1)
    c_seq = c_seq[:L]
    r_seq = r_seq[:L]
    q_seq = q_seq[:L]

    # For models with full concept output
    if model_name in ["dkt", "dkt+", "atdkt"]:
        full_preds = get_full_concept_predictions(model, model_name, c_seq, r_seq, q_seq)
        if full_preds is None or len(full_preds) == 0:
            return np.array([])
        # full_preds shape: (L-1, num_c)
        # KS score at each step = average across all concepts
        ks_scores = np.mean(full_preds, axis=1)
        return ks_scores

    # For other models: use probe concepts
    if probe_concepts is None:
        probe_concepts = list(range(min(num_c, 50)))

    n_probes = len(probe_concepts)
    all_probe_preds = []
    for pc in probe_concepts:
        preds = get_concept_prediction_at_step(model, model_name, c_seq, r_seq, pc, q_seq)
        if len(preds) > 0:
            all_probe_preds.append(preds)

    if len(all_probe_preds) == 0:
        return np.array([])

    # Stack and average: shape (n_probes, L-1) -> (L-1,)
    min_len = min(len(p) for p in all_probe_preds)
    stacked = np.array([p[:min_len] for p in all_probe_preds])
    ks_scores = np.mean(stacked, axis=0)
    return ks_scores


def run_continuity_test(max_users=200, max_steps=100):
    """Run the continuity test for all discovered models."""
    models_info = discover_models()
    results_step = []  # Table 9
    results_total = []  # Table 10
    all_model_ks_changes = {}  # For Figure 3

    for info in models_info:
        model_name = info["model_name"]
        dataset_name = info["dataset_name"]
        print(f"\n{'='*60}")
        print(f"Continuity Test: {model_name.upper()} on {dataset_name}")
        print(f"{'='*60}")

        try:
            model, data_config, full_data_config = load_trained_model(info)
        except Exception as e:
            print(f"  Skipping — load error: {e}")
            continue

        num_c = data_config.get("num_c", 123)

        try:
            _, valid_loader = get_validation_loader(info, full_data_config, batch_size=64)
        except Exception as e:
            print(f"  Skipping — data error: {e}")
            del model; gc.collect(); torch.cuda.empty_cache()
            continue

        # Get probe concepts for non-DKT models
        probe_concepts = get_top_concepts(data_config, top_k=min(num_c, 50))

        # Collect sequences
        all_sequences = []
        for data in valid_loader:
            if isinstance(data, (tuple, list)):
                dcur = data[0]
            else:
                dcur = data
            seqs = extract_sequences_from_batch(dcur)
            all_sequences.extend(seqs)
            if len(all_sequences) >= max_users * 2:
                break

        # Filter sequences with enough length
        long_seqs = [(c, r, q, vl) for c, r, q, vl in all_sequences if vl >= 20]
        long_seqs = long_seqs[:max_users]
        print(f"  Processing {len(long_seqs)} sequences (≥20 steps)")

        # Compute KS scores for each user
        all_step_changes = []  # per-step |delta|
        all_max_step_changes = []
        all_total_diffs = []
        all_total_ranges = []
        all_manhattan = []  # cumulative manhattan distances

        for idx, (c_seq, r_seq, q_seq, valid_len) in enumerate(long_seqs):
            if idx % 50 == 0:
                print(f"  Processing user {idx}/{len(long_seqs)}...")

            ks = _compute_ks_scores(model, model_name, c_seq, r_seq, q_seq,
                                    num_c, probe_concepts, max_steps)
            if len(ks) < 3:
                continue

            # Per-step changes
            deltas = np.abs(np.diff(ks))
            all_step_changes.append(np.mean(deltas))
            all_max_step_changes.append(np.max(deltas))

            # Total diff and range (over up to max_steps)
            total_diff = abs(ks[-1] - ks[0])
            total_range = np.max(ks) - np.min(ks)
            all_total_diffs.append(total_diff)
            all_total_ranges.append(total_range)

            # Cumulative manhattan distance at each step
            cumulative = np.cumsum(np.abs(np.diff(ks)))
            # Pad to max_steps
            padded = np.zeros(max_steps)
            padded[:len(cumulative)] = cumulative
            all_manhattan.append(padded)

        if len(all_step_changes) == 0:
            print("  No valid sequences — skipping")
            del model, valid_loader; gc.collect(); torch.cuda.empty_cache()
            continue

        # Table 9: avg/max step change
        avg_step = np.mean(all_step_changes) * 100
        max_step = np.mean(all_max_step_changes) * 100
        results_step.append({
            "Model": model_name.upper(),
            "Dataset": dataset_name,
            "Avg Step Change(%)": round(avg_step, 2),
            "Max Step Change(%)": round(max_step, 2),
        })

        # Table 10: total diff and range
        avg_diff = np.mean(all_total_diffs) * 100
        avg_range = np.mean(all_total_ranges) * 100
        results_total.append({
            "Model": model_name.upper(),
            "Dataset": dataset_name,
            "Total Diff(%)": round(avg_diff, 2),
            "Total Range(%)": round(avg_range, 2),
        })

        # Figure 3 data
        avg_manhattan = np.mean(all_manhattan, axis=0) * 100
        all_model_ks_changes[model_name.upper()] = avg_manhattan

        print(f"  Avg step change: {avg_step:.2f}%, Max step change: {max_step:.2f}%")
        print(f"  Total diff: {avg_diff:.2f}%, Total range: {avg_range:.2f}%")

        del model, valid_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Save Table 9
    df_step = pd.DataFrame(results_step)
    print("\n\n=== Continuity Test: Per-Step Changes (Table 9) ===")
    print(df_step.to_string(index=False))
    csv1 = os.path.join(RESULTS_DIR, "continuity_step_change.csv")
    df_step.to_csv(csv1, index=False)

    # Save Table 10
    df_total = pd.DataFrame(results_total)
    print("\n=== Continuity Test: Total Change (Table 10) ===")
    print(df_total.to_string(index=False))
    csv2 = os.path.join(RESULTS_DIR, "continuity_total_change.csv")
    df_total.to_csv(csv2, index=False)

    # Figure 3: Manhattan distance
    if all_model_ks_changes:
        _plot_continuity(all_model_ks_changes)

    return df_step, df_total


def _plot_continuity(model_ks_changes):
    """Plot Figure 3: cumulative KS change along time steps."""
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(model_ks_changes)))

    for (model_label, manhattan), color in zip(model_ks_changes.items(), colors):
        ax.plot(range(len(manhattan)), manhattan, label=model_label, color=color, linewidth=2)

    ax.set_title("Continuity Test: Avg Cumulative KS Change Along Time Steps", fontsize=13)
    ax.set_xlabel("Time Step", fontsize=12)
    ax.set_ylabel("Cumulative KS Change (%)", fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    fig_path = os.path.join(PLOTS_DIR, "continuity_manhattan.png")
    plt.savefig(fig_path, dpi=150)
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Figure 3 saved to {fig_path}")


if __name__ == "__main__":
    run_continuity_test()
