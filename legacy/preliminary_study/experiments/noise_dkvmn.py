import os
import sys
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.dkvmn import DKVMN 
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def inject_noise(r_seqs, alpha):
    noisy_r_seqs = []
    for seq in r_seqs:
        mask = np.random.random(len(seq)) < alpha
        noisy_seq = np.where(mask, 1 - seq, seq)
        # .copy() prevents 'non-writable' UserWarnings
        noisy_r_seqs.append(noisy_seq.astype(np.int64).copy())
    return noisy_r_seqs

def evaluate(model, loader, device):
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # DKT used qshft, but DKVMN predicts the current 'q' in the sequence
            q, r = q.long().to(device), r.long().to(device)
            m = m.bool().to(device)
            
            # FIX 1: DKVMN returns (p, Mv). Unpack the tuple.
            p, _ = model(q, r)
            
            # FIX 2: No .gather() needed! p is [batch, seq], already aligned with r.
            p_filtered = torch.masked_select(p, m)
            t_filtered = torch.masked_select(r, m).float()
            
            y_trues.append(t_filtered.cpu().numpy())
            y_scores.append(p_filtered.cpu().numpy())
            
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(">>> Starting DKVMN Noise Experiment...", flush=True)

    dataset = ASSIST2009(100)
    
    # FIX 3: Hyperparameters MUST match your checkpoint (from your error log)
    model = DKVMN(num_q=dataset.num_q, dim_s=50, size_m=20).to(device)
    
    ckpt_path = os.path.join("ckpts", "dkvmn", args.dataset_name, "model.ckpt")
    if os.path.exists(ckpt_path):
        # FIX 4: Use 'map_location', not 'map_list'
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Successfully loaded checkpoint: {ckpt_path}")
    else:
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    # Baseline
    loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
    auc_clean = evaluate(model, loader, device)
    
    pure_r = [seq.copy() for seq in dataset.r_seqs]
    print(f"\nDKVMN Baseline AUC: {auc_clean:.4f}")
    
    for alpha in args.alphas:
        dataset.r_seqs = inject_noise(pure_r, alpha)
        noisy_loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
        auc_noisy = evaluate(model, noisy_loader, device)
        print(f"Alpha: {alpha:<5} | Noisy AUC: {auc_noisy:.4f} | Drop: {auc_clean-auc_noisy:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    parser.add_argument("--alphas", type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5])
    # Added back to prevent 'unrecognized argument' error if you use it in terminal
    parser.add_argument("--model_name", type=str, default="dkvmn")
    main(parser.parse_args())