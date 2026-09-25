import os
import sys
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.sakt import SAKT 
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def inject_noise(r_seqs, alpha):
    noisy_r_seqs = []
    for seq in r_seqs:
        mask = np.random.random(len(seq)) < alpha
        noisy_seq = np.where(mask, 1 - seq, seq)
        noisy_r_seqs.append(noisy_seq.astype(np.int64).copy())
    return noisy_r_seqs

def evaluate(model, loader, device):
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # SAKT requires (q, r, qry)
            # q: past questions, r: past responses, qshft: the questions we are predicting
            q, r, qshft = q.long().to(device), r.long().to(device), qshft.long().to(device)
            rshft, m = rshft.float().to(device), m.bool().to(device)
            
            # 1. SAKT forward returns (p, attn_weights)
            p, _ = model(q, r, qshft)
            
            # 2. Filter with mask (p is already aligned with rshft in SAKT)
            p_filtered = torch.masked_select(p, m)
            t_filtered = torch.masked_select(rshft, m)
            
            y_trues.append(t_filtered.cpu().numpy())
            y_scores.append(p_filtered.cpu().numpy())
            
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(">>> Starting SAKT Noise Experiment...", flush=True)

    dataset = ASSIST2009(100)
    
    # Initialize SAKT
    # Note: Ensure these hyperparameters (d=100, num_attn_heads=5) match your checkpoint!
    model = SAKT(
        num_q=dataset.num_q, 
        n=100, 
        d=100, 
        num_attn_heads=5, 
        dropout=0.1
    ).to(device)
    
    ckpt_path = os.path.join("ckpts", "sakt", args.dataset_name, "model.ckpt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Successfully loaded checkpoint: {ckpt_path}")
    else:
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    # 1. Baseline
    loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
    auc_clean = evaluate(model, loader, device)
    
    pure_r = [seq.copy() for seq in dataset.r_seqs]
    print(f"\nSAKT Baseline AUC: {auc_clean:.4f}")
    print("-" * 50)
    
    # 2. Noise Loop
    for alpha in args.alphas:
        dataset.r_seqs = inject_noise(pure_r, alpha)
        noisy_loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
        auc_noisy = evaluate(model, noisy_loader, device)
        print(f"Alpha: {alpha:<5} | Noisy AUC: {auc_noisy:.4f} | Drop: {auc_clean-auc_noisy:.4f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    parser.add_argument("--alphas", type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5])
    parser.add_argument("--model_name", type=str, default="sakt")
    main(parser.parse_args())