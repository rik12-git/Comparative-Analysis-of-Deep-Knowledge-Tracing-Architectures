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

from models.sakt import SAKT
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def evaluate(model, loader, device, max_n):
    model.eval()
    y_trues, y_scores = [], []
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # --- THE "NO-SURGERY" FIX ---
            # SAKT's P is fixed at max_n. If the current batch is shorter 
            # (e.g., k=5), we pad it back to max_n so M + P doesn't crash.
            curr_len = q.shape[1]
            if curr_len < max_n:
                pad_amt = max_n - curr_len
                q = torch.nn.functional.pad(q, (0, pad_amt))
                r = torch.nn.functional.pad(r, (0, pad_amt))
                qshft = torch.nn.functional.pad(qshft, (0, pad_amt))
                rshft = torch.nn.functional.pad(rshft, (0, pad_amt))
                # Keep mask as False for padded area so it's ignored in AUC
                m = torch.nn.functional.pad(m, (0, pad_amt), value=False)
            
            q, r, qshft = q.long().to(device), r.long().to(device), qshft.long().to(device)
            rshft, m = rshft.float().to(device), m.bool().to(device)
            
            # Now p will always be size [batch, max_n]
            p, _ = model(q, r, qshft)
            
            # Mask select only picks the original 'k' interactions we care about
            p_filtered = torch.masked_select(p, m)
            t_filtered = torch.masked_select(rshft, m)
            
            y_trues.append(t_filtered.cpu().numpy())
            y_scores.append(p_filtered.cpu().numpy())
            
    if len(np.concatenate(y_trues)) == 0: return 0.5
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f">>> Running SAKT Truncation (Safe Mode) on {device}")

    # 1. Load Dataset (n=100)
    max_n = 100
    dataset = ASSIST2009(max_n)
    num_q = dataset.num_q
    orig_q, orig_r = [s.copy() for s in dataset.q_seqs], [s.copy() for s in dataset.r_seqs]

    # 2. Load Model
    model = SAKT(num_q=num_q, n=max_n, d=100, num_attn_heads=5, dropout=0.1).to(device)
    ckpt_path = os.path.join("ckpts", "sakt", args.dataset_name, "model.ckpt")
    
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Loaded: {ckpt_path}")
    else:
        print("Error: Checkpoint not found!")
        return

    # 3. Truncation Loop
    ks = [5, 10, 20, 50, -1]
    results_auc, labels = [], []

    for k in ks:
        if k == -1:
            dataset.q_seqs, dataset.r_seqs = [s.copy() for s in orig_q], [s.copy() for s in orig_r]
            label = "Full"
        else:
            dataset.q_seqs, dataset.r_seqs = [s[:k] for s in orig_q], [s[:k] for s in orig_r]
            label = str(k)

        loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
        # Pass max_n (100) to the evaluate function
        auc = evaluate(model, loader, device, max_n)
        results_auc.append(auc)
        labels.append(label)
        print(f"Length {label:<5} | AUC: {auc:.4f}")

    # 4. Plotting
    plt.plot(labels, results_auc, marker='^', color='green')
    plt.title('SAKT Performance vs. Interaction History')
    plt.xlabel('k (interactions)')
    plt.ylabel('AUC')
    plt.grid(True)
    plt.savefig("result/sakt_truncation_safe.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())