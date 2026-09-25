import os
import sys
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.dkvmn import DKVMN
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def evaluate(model, loader, device):
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            q, r = q.long().to(device), r.long().to(device)
            m = m.bool().to(device)
            
            # FIX 1: DKVMN returns (p, Mv). We only need 'p'.
            # Alignment: p corresponds to the questions in 'q'
            p, _ = model(q, r)
            
            # FIX 2: No .gather() needed for DKVMN
            p_filtered = torch.masked_select(p, m)
            t_filtered = torch.masked_select(r, m).float()
            
            y_trues.append(t_filtered.cpu().numpy())
            y_scores.append(p_filtered.cpu().numpy())
            
    if len(np.concatenate(y_trues)) == 0: 
        return 0.5
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Running DKVMN Truncation Experiment on {device}")

    # 1. Load Original Dataset
    full_dataset = ASSIST2009(100)
    num_q = full_dataset.num_q
    
    # Save the original sequences
    orig_q = [seq.copy() for seq in full_dataset.q_seqs]
    orig_r = [seq.copy() for seq in full_dataset.r_seqs]

    # 2. Load Model 
    # Hyperparameters match your working DKVMN checkpoint (dim_s=50, size_m=20)
    model = DKVMN(num_q=num_q, dim_s=50, size_m=20).to(device)
    ckpt_path = os.path.join("ckpts", "dkvmn", args.dataset_name, "model.ckpt")
    
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print(f"Error: No checkpoint found at {ckpt_path}")
        return

    # 3. Define Truncation Levels (k)
    ks = [5, 10, 20, 50, -1]
    results_auc = []
    labels = []

    print("\n" + "-"*40)
    print(f"{'Length (k)':<12} | {'AUC':<10}")
    print("-"*40)

    for k in ks:
        # Slice sequences to length k
        if k == -1:
            full_dataset.q_seqs = [seq.copy() for seq in orig_q]
            full_dataset.r_seqs = [seq.copy() for seq in orig_r]
            label = "Full"
        else:
            # We take the FIRST k interactions
            full_dataset.q_seqs = [seq[:k] for seq in orig_q]
            full_dataset.r_seqs = [seq[:k] for seq in orig_r]
            label = str(k)

        # Evaluate
        loader = DataLoader(full_dataset, batch_size=256, collate_fn=collate_fn)
        auc = evaluate(model, loader, device)
        
        results_auc.append(auc)
        labels.append(label)
        print(f"{label:<12} | {auc:.4f}")

    # 4. Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(labels, results_auc, marker='s', linestyle='-', color='purple', linewidth=2)
    plt.title(f'DKVMN Performance vs. Interaction History ({args.dataset_name})')
    plt.xlabel('Number of Observed Interactions (k)')
    plt.ylabel('AUC')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save the plot
    os.makedirs("result", exist_ok=True)
    plot_path = "result/dkvmn_truncation_plot.png"
    plt.savefig(plot_path)
    print(f"\n>>> Plot saved to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="dkvmn")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())