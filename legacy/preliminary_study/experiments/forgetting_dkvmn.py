import os
import sys
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.dkvmn import DKVMN
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def run_forgetting_test(model, loader, k_gap, device):
    model.eval()
    diffs = []
    
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # Sequence must be long enough for: 5 steps + gap + 1 target
            if q.size(1) <= 6 + k_gap:
                continue
                
            q, r = q.long().to(device), r.long().to(device)
            
            # 1. Get prediction BEFORE the gap
            # DKVMN output 'p' is [batch, seq_len] aligned with current 'q'
            p_full, _ = model(q, r)
            
            # We save the predicted probability for the question at index 5
            p_before = p_full[:, 5]
            
            # 2. Simulate Gap: Insert k_gap dummy steps
            q_gap = q.clone()
            r_gap = r.clone()
            
            # We want to see how the model's belief about the question at index 5
            # changes after 'k' steps of nothingness.
            # We shift the remaining real data forward or simply fill with zeros.
            # To simulate a "waiting period", we zero out interactions from index 5 onwards
            # and place the target question after the gap.
            
            target_q = q[:, 5].clone()
            
            # Zero out the gap period
            q_gap[:, 5:5+k_gap] = 0 
            r_gap[:, 5:5+k_gap] = 0
            
            # Place the original question from index 5 into the index (5 + k_gap)
            q_gap[:, 5+k_gap] = target_q
            # We don't care about r_gap at that index because we are predicting it
            
            # 3. Get prediction AFTER the gap
            p_gap_full, _ = model(q_gap, r_gap)
            p_after = p_gap_full[:, 5 + k_gap]
            
            # Calculate Delta: (After - Before)
            delta = (p_after - p_before).cpu().numpy()
            diffs.extend(delta)
            
    return np.mean(diffs) if diffs else 0

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_dataset = ASSIST2009(100)
    num_q = full_dataset.num_q
    
    # Using your working DKVMN hyperparameters (dim_s=50, size_m=20)
    model = DKVMN(num_q=num_q, dim_s=50, size_m=20).to(device)
    
    ckpt_path = os.path.join("ckpts", "dkvmn", args.dataset_name, "model.ckpt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f">>> Loaded DKVMN checkpoint: {ckpt_path}")
    else:
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return
    
    loader = DataLoader(full_dataset, batch_size=256, collate_fn=collate_fn)
    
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
    plt.plot(gaps, decay_results, marker='o', color='blue', linestyle='-')
    plt.axhline(0, color='black', lw=1, ls='--') 
    plt.title("Knowledge Decay Analysis (DKVMN Forgetting)")
    plt.xlabel("Gap Length (Dummy Interactions)")
    plt.ylabel("Change in P(Correct) [After - Before]")
    plt.grid(True, alpha=0.3)
    
    os.makedirs("result", exist_ok=True)
    plt.savefig("result/dkvmn_forgetting_curve.png")
    print("="*45)
    print(">>> Plot saved to result/dkvmn_forgetting_curve.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="dkvmn")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())