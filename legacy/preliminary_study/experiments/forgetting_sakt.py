import os
import sys
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.sakt import SAKT
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def run_forgetting_test(model, loader, k_gap, device):
    model.eval()
    diffs = []
    
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # We need enough sequence length for: 5 steps + k_gap + 1 target
            if q.size(1) <= 6 + k_gap:
                continue
                
            q, r, qshft = q.long().to(device), r.long().to(device), qshft.long().to(device)
            
            # 1. Get prediction BEFORE the gap
            # SAKT predicts for the 'qshft' (query) sequence.
            # Index 4 in qshft is the question at timestep 5.
            p_full, _ = model(q, r, qshft)
            p_before = p_full[:, 4] 
            
            # 2. Simulate Gap
            q_gap = q.clone()
            r_gap = r.clone()
            qry_gap = qshft.clone()
            
            # Identify the target question (the one we predicted before)
            target_qry = qshft[:, 4].clone()
            
            # Zero out the interactions and queries during the gap
            q_gap[:, 5:5+k_gap] = 0
            r_gap[:, 5:5+k_gap] = 0
            qry_gap[:, 5:5+k_gap] = 0
            
            # Place our target query at the end of the gap
            qry_gap[:, 4+k_gap] = target_qry
            
            # 3. Get prediction AFTER the gap
            p_gap_full, _ = model(q_gap, r_gap, qry_gap)
            p_after = p_gap_full[:, 4 + k_gap]
            
            # Calculate Delta
            delta = (p_after - p_before).cpu().numpy()
            diffs.extend(delta)
            
    return np.mean(diffs) if diffs else 0

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = ASSIST2009(100)
    
    # Initialize SAKT with your trained hyperparameters
    # Note: Ensure n, d, and num_attn_heads match your model.ckpt!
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
        print(f">>> Loaded SAKT checkpoint: {ckpt_path}")
    else:
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return
    
    loader = DataLoader(dataset, batch_size=256, collate_fn=collate_fn)
    
    gaps = [0, 5, 10, 20, 40, 80]
    decay_results = []
    
    print("\n" + "="*45)
    print(f"{'Gap Size (k)':<15} | {'Avg. Prob Change':<20}")
    print("-" * 45)
    
    for k in gaps:
        avg_delta = run_forgetting_test(model, loader, k, device)
        decay_results.append(avg_delta)
        print(f"{k:<15} | {avg_delta:.4f}")
        
    # Plotting
    plt.figure(figsize=(10, 6))
    plt.plot(gaps, decay_results, marker='^', color='green', linestyle='-')
    plt.axhline(0, color='black', lw=1, ls='--') 
    plt.title("Knowledge Decay Analysis (SAKT Forgetting)")
    plt.xlabel("Gap Length (Dummy Interactions)")
    plt.ylabel("Change in P(Correct) [After - Before]")
    plt.grid(True, alpha=0.3)
    
    os.makedirs("result", exist_ok=True)
    plt.savefig("result/sakt_forgetting_curve.png")
    print("="*45)
    print(">>> Plot saved to result/sakt_forgetting_curve.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="sakt")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())