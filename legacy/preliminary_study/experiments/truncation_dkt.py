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

from models.dkt import DKT
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def evaluate(model, loader, device):
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # Fix data types for CPU/GPU compatibility
            q, r, qshft = q.long().to(device), r.long().to(device), qshft.long().to(device)
            rshft, m = rshft.float().to(device), m.bool().to(device)
            
            output = model(q, r)
            output = output.gather(2, qshft.unsqueeze(2)).squeeze(2)
            
            output = torch.masked_select(output, m)
            targs = torch.masked_select(rshft, m)
            
            y_trues.append(targs.cpu().numpy())
            y_scores.append(output.cpu().numpy())
            
    if len(np.concatenate(y_trues)) == 0: return 0.5
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Running Truncation Experiment on {device}")

    # 1. Load Original Dataset
    full_dataset = ASSIST2009(100)
    num_q = full_dataset.num_q
    
    # Save the original full-length sequences
    orig_q = [seq.copy() for seq in full_dataset.q_seqs]
    orig_r = [seq.copy() for seq in full_dataset.r_seqs]

    # 2. Load Model
    model = DKT(num_q=num_q, emb_size=100, hidden_size=100).to(device)
    ckpt_path = os.path.join("ckpts", args.model_name, args.dataset_name, "model.ckpt")
    
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("Error: No checkpoint found!")
        return

    # 3. Define Truncation Levels (k)
    # We use -1 to represent 'Full Sequence'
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
    plt.plot(labels, results_auc, marker='o', linestyle='-', color='b', linewidth=2)
    plt.title(f'DKT Performance vs. Interaction History ({args.dataset_name})')
    plt.xlabel('Number of Observed Interactions (k)')
    plt.ylabel('AUC')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    # Save the plot
    plot_path = "result/truncation_plot.png"
    os.makedirs("result", exist_ok=True)
    plt.savefig(plot_path)
    print(f"\n>>> Experiment Complete. Plot saved to: {plot_path}")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="dkt")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())