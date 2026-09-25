import os
import sys
import torch
import numpy as np
import argparse
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.dkt import DKT
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009

def run_forgetting_test(model, loader, k_gap, device):
    model.eval()
    diffs = []
    
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            # We only want sequences long enough to have 5 steps + gap + 1 target
            if q.size(1) <= 6 + k_gap:
                continue
                
            q, r = q.long().to(device), r.long().to(device)
            
            # 1. Get prediction BEFORE the gap (at step 5)
            # Output shape: [batch, seq_len, num_q]
            output_full = model(q, r)
            
            # Probabilities for the questions at step 6 (index 5)
            # We pick the prediction for the question that actually appears at step 6
            target_q = q[:, 5].unsqueeze(1) 
            p_before = output_full[:, 4].gather(1, target_q).squeeze()
            
            # 2. Simulate Gap: Zero out interactions from index 5 to 5+k_gap
            q_gap = q.clone()
            r_gap = r.clone()
            
            # We "zero out" the interactions to simulate a period of no activity/neutral activity
            q_gap[:, 5:5+k_gap] = 0 
            r_gap[:, 5:5+k_gap] = 0
            
            output_gap = model(q_gap, r_gap)
            
            # 3. Get prediction AFTER the gap
            # We look at the prediction for the SAME question, but after the gap
            p_after = output_gap[:, 4 + k_gap].gather(1, target_q).squeeze()
            
            # Calculate Delta: (After - Before)
            delta = (p_after - p_before).cpu().numpy()
            diffs.extend(delta)
            
    return np.mean(diffs) if diffs else 0

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_dataset = ASSIST2009(100)
    num_q = full_dataset.num_q
    
    model = DKT(num_q=num_q, emb_size=100, hidden_size=100).to(device)
    ckpt_path = os.path.join("ckpts", args.model_name, args.dataset_name, "model.ckpt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    
    loader = DataLoader(full_dataset, batch_size=256, collate_fn=collate_fn)
    
    # Test different gap lengths
    gaps = [0, 5, 10, 20, 40, 80]
    decay_results = []
    
    print("\n" + "="*40)
    print(f"{'Gap Size (k)':<15} | {'Avg. Prob Change':<20}")
    print("-" * 40)
    
    for k in gaps:
        avg_delta = run_forgetting_test(model, loader, k, device)
        decay_results.append(avg_delta)
        print(f"{k:<15} | {avg_delta:.4f}")
        
    # Plotting the Forgetting Curve
    plt.figure(figsize=(10, 6))
    plt.plot(gaps, decay_results, marker='s', color='red', linestyle='--')
    plt.axhline(0, color='black', lw=1, ls='-') # Baseline (No change)
    plt.title("Knowledge Decay Analysis (Forgetting Test)")
    plt.xlabel("Gap Length (Dummy Interactions)")
    plt.ylabel("Change in P(Correct) [After - Before]")
    plt.grid(True, alpha=0.3)
    
    os.makedirs("result", exist_ok=True)
    plt.savefig("result/forgetting_curve.png")
    print("="*40)
    print(">>> Plot saved to result/forgetting_curve.png")
    plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="dkt")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    main(parser.parse_args())