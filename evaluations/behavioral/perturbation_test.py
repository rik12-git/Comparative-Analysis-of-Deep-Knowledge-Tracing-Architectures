"""
Perturbation Test (Section 3.2.1 of the paper)
================================================
Tests monotonicity and robustness via insertion, deletion, and flip of a
single interaction at the midpoint of each user sequence.

Outputs:
  - Tables 6, 7, 8: Pass rates for insertion / deletion / flip
  - Figures 1, 2: Average and max impact from perturbation over time steps
"""

import os
import sys
import gc
import copy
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
    get_sequence_predictions,
    extract_sequences_from_batch,
    RESULTS_DIR,
    PLOTS_DIR,
    device,
)


def _run_perturbation_for_sequences(model, model_name, sequences, max_users=500):
    """
    Run insertion / deletion / flip perturbation on a list of sequences.
    Returns dicts of pass rates and per-timestep impact arrays.
    """
    insert_passes_pos, insert_total_pos = 0, 0
    insert_passes_neg, insert_total_neg = 0, 0
    delete_passes_pos, delete_total_pos = 0, 0
    delete_passes_neg, delete_total_neg = 0, 0
    flip_passes, flip_total = 0, 0

    # For impact tracking: collect per-offset impacts
    max_offset = 50
    insert_impacts_pos = []  # list of arrays
    insert_impacts_neg = []
    delete_impacts_pos = []
    delete_impacts_neg = []
    flip_impacts = []

    n_processed = 0
    for c_seq, r_seq, q_seq, valid_len in sequences:
        if valid_len < 6:
            continue
        if n_processed >= max_users:
            break
        n_processed += 1

        L = valid_len
        tp = L // 2  # perturbation point (in the full sequence, 0-indexed)

        # Original predictions (L-1 predictions for steps 1..L-1)
        orig_preds = get_sequence_predictions(model, model_name, c_seq[:L], r_seq[:L], q_seq[:L])

        if len(orig_preds) == 0:
            continue

        # Determine the correctness label at tp
        r_tp = int(r_seq[tp].item())
        c_tp = c_seq[tp].clone()
        q_tp = q_seq[tp].clone()

        # ---- INSERTION TEST ----
        # Insert a new interaction at position tp (between tp-1 and tp)
        for insert_label in [1, 0]:
            c_ins = torch.cat([c_seq[:tp], c_tp.unsqueeze(0), c_seq[tp:L]])
            r_ins = torch.cat([r_seq[:tp], torch.tensor([float(insert_label)], device=r_seq.device), r_seq[tp:L]])
            q_ins = torch.cat([q_seq[:tp], q_tp.unsqueeze(0), q_seq[tp:L]])

            ins_preds = get_sequence_predictions(model, model_name, c_ins, r_ins, q_ins)
            if len(ins_preds) == 0:
                continue

            # Compare predictions for future interactions (after tp)
            # In original: positions tp .. L-2 (0-indexed in preds)
            # In inserted: positions tp+1 .. L-1 (shifted by 1)
            impacts = []
            passes = 0
            total = 0
            for offset in range(min(L - tp - 1, max_offset)):
                orig_idx = tp + offset
                ins_idx = tp + 1 + offset
                if orig_idx >= len(orig_preds) or ins_idx >= len(ins_preds):
                    break
                diff = ins_preds[ins_idx] - orig_preds[orig_idx]
                impacts.append(diff)
                if insert_label == 1:
                    if diff > 0:
                        passes += 1
                else:
                    if diff < 0:
                        passes += 1
                total += 1

            if insert_label == 1:
                insert_passes_pos += passes
                insert_total_pos += total
                if len(impacts) > 0:
                    padded = np.zeros(max_offset)
                    padded[:len(impacts)] = impacts
                    insert_impacts_pos.append(padded)
            else:
                insert_passes_neg += passes
                insert_total_neg += total
                if len(impacts) > 0:
                    padded = np.zeros(max_offset)
                    padded[:len(impacts)] = impacts
                    insert_impacts_neg.append(padded)

        # ---- DELETION TEST ----
        c_del = torch.cat([c_seq[:tp], c_seq[tp + 1:L]])
        r_del = torch.cat([r_seq[:tp], r_seq[tp + 1:L]])
        q_del = torch.cat([q_seq[:tp], q_seq[tp + 1:L]])

        del_preds = get_sequence_predictions(model, model_name, c_del, r_del, q_del)
        if len(del_preds) > 0:
            del_impacts = []
            d_passes = 0
            d_total = 0
            for offset in range(min(L - tp - 2, max_offset)):
                orig_idx = tp + 1 + offset  # skip tp itself in original
                del_idx = tp + offset
                if orig_idx >= len(orig_preds) or del_idx >= len(del_preds):
                    break
                diff = del_preds[del_idx] - orig_preds[orig_idx]
                del_impacts.append(diff)
                if r_tp == 1:
                    if diff < 0:
                        d_passes += 1
                else:
                    if diff > 0:
                        d_passes += 1
                d_total += 1

            if r_tp == 1:
                delete_passes_pos += d_passes
                delete_total_pos += d_total
                if len(del_impacts) > 0:
                    padded = np.zeros(max_offset)
                    padded[:len(del_impacts)] = del_impacts
                    delete_impacts_pos.append(padded)
            else:
                delete_passes_neg += d_passes
                delete_total_neg += d_total
                if len(del_impacts) > 0:
                    padded = np.zeros(max_offset)
                    padded[:len(del_impacts)] = del_impacts
                    delete_impacts_neg.append(padded)

        # ---- FLIP TEST ----
        r_flip = r_seq[:L].clone()
        r_flip[tp] = 1.0 - r_flip[tp]

        flip_preds = get_sequence_predictions(model, model_name, c_seq[:L], r_flip, q_seq[:L])
        if len(flip_preds) > 0:
            f_impacts = []
            f_passes = 0
            f_total = 0
            for offset in range(min(L - tp - 1, max_offset)):
                idx = tp + offset
                if idx >= len(orig_preds) or idx >= len(flip_preds):
                    break
                diff = flip_preds[idx] - orig_preds[idx]
                f_impacts.append(diff)
                if r_tp == 1:  # flipped from 1→0, expect decrease
                    if diff < 0:
                        f_passes += 1
                else:  # flipped from 0→1, expect increase
                    if diff > 0:
                        f_passes += 1
                f_total += 1

            flip_passes += f_passes
            flip_total += f_total
            if len(f_impacts) > 0:
                padded = np.zeros(max_offset)
                padded[:len(f_impacts)] = f_impacts
                flip_impacts.append(padded)

    # Compute pass rates
    insert_pass_rate = (insert_passes_pos + insert_passes_neg) / max(insert_total_pos + insert_total_neg, 1) * 100
    delete_pass_rate = (delete_passes_pos + delete_passes_neg) / max(delete_total_pos + delete_total_neg, 1) * 100
    flip_pass_rate = flip_passes / max(flip_total, 1) * 100

    # Compute average impacts
    def _avg_impact(impacts_list):
        if len(impacts_list) == 0:
            return np.zeros(max_offset)
        return np.mean(impacts_list, axis=0)

    def _max_impact(impacts_list):
        if len(impacts_list) == 0:
            return np.zeros(max_offset)
        return np.max(np.abs(impacts_list), axis=0)

    results = {
        "insert_pass_rate": round(insert_pass_rate, 1),
        "delete_pass_rate": round(delete_pass_rate, 1),
        "flip_pass_rate": round(flip_pass_rate, 1),
        "insert_avg_impact_pos": _avg_impact(insert_impacts_pos),
        "insert_avg_impact_neg": _avg_impact(insert_impacts_neg),
        "insert_max_impact_pos": _max_impact(insert_impacts_pos),
        "insert_max_impact_neg": _max_impact(insert_impacts_neg),
        "delete_avg_impact_pos": _avg_impact(delete_impacts_pos),
        "delete_avg_impact_neg": _avg_impact(delete_impacts_neg),
        "flip_avg_impact": _avg_impact(flip_impacts),
        "flip_max_impact": _max_impact(flip_impacts),
        "n_users": n_processed,
    }
    return results


def run_perturbation_test(max_users=300):
    """Run the perturbation test for all discovered models."""
    models_info = discover_models()
    all_results = []

    for info in models_info:
        model_name = info["model_name"]
        dataset_name = info["dataset_name"]
        print(f"\n{'='*60}")
        print(f"Perturbation Test: {model_name.upper()} on {dataset_name}")
        print(f"{'='*60}")

        try:
            model, data_config, full_data_config = load_trained_model(info)
        except Exception as e:
            print(f"  Skipping — load error: {e}")
            continue

        try:
            _, valid_loader = get_validation_loader(info, full_data_config, batch_size=64)
        except Exception as e:
            print(f"  Skipping — data error: {e}")
            del model; gc.collect(); torch.cuda.empty_cache()
            continue

        # Collect sequences from validation set
        all_sequences = []
        for data in valid_loader:
            if isinstance(data, (tuple, list)):
                dcur = data[0]
            else:
                dcur = data
            seqs = extract_sequences_from_batch(dcur)
            all_sequences.extend(seqs)
            if len(all_sequences) >= max_users:
                break

        print(f"  Collected {len(all_sequences)} sequences")
        results = _run_perturbation_for_sequences(model, model_name, all_sequences, max_users)

        row = {
            "Model": model_name.upper(),
            "Dataset": dataset_name,
            "Insertion Pass Rate(%)": results["insert_pass_rate"],
            "Deletion Pass Rate(%)": results["delete_pass_rate"],
            "Flip Pass Rate(%)": results["flip_pass_rate"],
            "N Users": results["n_users"],
        }
        all_results.append(row)

        # Store impact arrays for plotting
        results["model_name"] = model_name.upper()
        _plot_perturbation_impact(results, model_name.upper(), dataset_name)

        print(f"  Insert: {results['insert_pass_rate']:.1f}%  "
              f"Delete: {results['delete_pass_rate']:.1f}%  "
              f"Flip: {results['flip_pass_rate']:.1f}%")

        del model, valid_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Save tables
    df = pd.DataFrame(all_results)
    print("\n\n=== Perturbation Test Results ===")
    print(df.to_string(index=False))

    csv_path = os.path.join(RESULTS_DIR, "perturbation_test_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    return df


def _plot_perturbation_impact(results, model_label, dataset_name):
    """Plot average and max impact from perturbation."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Perturbation Test: {model_label} on {dataset_name}", fontsize=14)

    offsets = np.arange(len(results["insert_avg_impact_pos"]))

    # Average impact from insertion
    ax = axes[0, 0]
    ax.plot(offsets, results["insert_avg_impact_pos"] * 100, label="Positive insertion", color="blue")
    ax.plot(offsets, results["insert_avg_impact_neg"] * 100, label="Negative insertion", color="red")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Avg Impact from Insertion")
    ax.set_xlabel("Time steps after perturbation")
    ax.set_ylabel("Avg impact (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Max impact from insertion
    ax = axes[0, 1]
    ax.plot(offsets, results["insert_max_impact_pos"] * 100, label="Positive insertion", color="blue")
    ax.plot(offsets, results["insert_max_impact_neg"] * 100, label="Negative insertion", color="red")
    ax.set_title("Max Impact from Insertion")
    ax.set_xlabel("Time steps after perturbation")
    ax.set_ylabel("Max impact (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Average impact from deletion
    ax = axes[1, 0]
    ax.plot(offsets, results["delete_avg_impact_pos"] * 100, label="Positive deletion", color="blue")
    ax.plot(offsets, results["delete_avg_impact_neg"] * 100, label="Negative deletion", color="red")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Avg Impact from Deletion")
    ax.set_xlabel("Time steps after perturbation")
    ax.set_ylabel("Avg impact (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Average impact from flip
    ax = axes[1, 1]
    ax.plot(offsets, results["flip_avg_impact"] * 100, label="Flip impact", color="green")
    ax.plot(offsets, results["flip_max_impact"] * 100, label="Flip max impact", color="orange", linestyle="--")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
    ax.set_title("Impact from Flip")
    ax.set_xlabel("Time steps after perturbation")
    ax.set_ylabel("Impact (%)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = os.path.join(PLOTS_DIR, f"perturbation_{model_label}_{dataset_name}.png")
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Plot saved to {fig_path}")


if __name__ == "__main__":
    run_perturbation_test()
