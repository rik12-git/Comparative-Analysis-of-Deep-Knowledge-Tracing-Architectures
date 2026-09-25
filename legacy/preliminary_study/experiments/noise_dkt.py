import os
import sys
import torch
import numpy as np
import argparse
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

# Add the parent directory to sys.path so we can import modules from the root
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from models.dkt import DKT
from models.utils import collate_fn
from data_loaders.assist2009 import ASSIST2009 # Adjust if using a different dataset

print("--- DEBUG: SCRIPT HAS STARTED SUCCESSFULLY ---", flush=True)
def inject_noise(r_seqs, alpha=0.1):
    """
    Flips alpha% of the correctness labels.
    1 -> 0 (Careless Mistake)
    0 -> 1 (Lucky Guess)
    """
    noisy_r_seqs = []
    for seq in r_seqs:
        # Generate a mask where 'True' means we flip the bit
        mask = np.random.random(len(seq)) < alpha
        # Use XOR or simple 1-x to flip the values where mask is True
        noisy_seq = np.where(mask, 1 - seq, seq)
        noisy_r_seqs.append(noisy_seq.astype(np.int64))
    return noisy_r_seqs

def evaluate(model, loader, device):
    model.eval()
    y_trues, y_scores = [], []
    
    with torch.no_grad():
        for q, r, qshft, rshft, m in loader:
            
            # --- THE FIX: Force inputs to be whole numbers (longs) ---
            q = q.long().to(device)
            r = r.long().to(device)
            qshft = qshft.long().to(device)
            
            # Targets stay as floats, mask becomes boolean
            rshft = rshft.float().to(device)
            m = m.bool().to(device)
            
            # 1. DKT forward 
            output = model(q, r)
            
            # 2. Gather prediction for the specific next question
            output = output.gather(2, qshft.unsqueeze(2)).squeeze(2)
            
            # 3. Filter out padding using the mask
            output = torch.masked_select(output, m)
            targs = torch.masked_select(rshft, m)
            
            y_trues.append(targs.cpu().numpy())
            y_scores.append(output.cpu().numpy())
            
    return roc_auc_score(np.concatenate(y_trues), np.concatenate(y_scores))
def main(args):
    print(">>> Starting Experiment...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load Data
    full_dataset = ASSIST2009(100) 
    num_questions = full_dataset.num_q 
    print(f">>> Dataset Loaded. Questions: {num_questions}", flush=True)
    
    # 2. Initialize Model
    model = DKT(num_q=num_questions, emb_size=100, hidden_size=100).to(device)
    
    ckpt_path = os.path.join("ckpts", args.model_name, args.dataset_name, "model.ckpt")
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"Successfully loaded checkpoint: {ckpt_path}", flush=True)
    else:
        print(f"Error: Checkpoint not found at {ckpt_path}")
        return

    # 3. Baseline (Clean) AUC - WE ONLY DO THIS ONCE
    print("Evaluating Clean AUC...", flush=True)
    test_loader_clean = DataLoader(full_dataset, batch_size=256, collate_fn=collate_fn)
    auc_clean = evaluate(model, test_loader_clean, device)

    # Keep a pristine copy of the original answers so we don't permanently corrupt them
    pure_r_seqs = [seq.copy() for seq in full_dataset.r_seqs]

    # Print a nice table header
    print("\n" + "="*50)
    print(f"RESULTS: {args.model_name.upper()} | {args.dataset_name}")
    print(f"{'Alpha':<10} | {'Clean AUC':<10} | {'Noisy AUC':<10} | {'Robustness Drop':<15}")
    print("-" * 50)

    # 4. Loop through each alpha value
    for alpha in args.alphas:
        # Reset the dataset to the clean, original version
        full_dataset.r_seqs = [seq.copy() for seq in pure_r_seqs]
        
        # Inject the current level of noise
        full_dataset.r_seqs = inject_noise(full_dataset.r_seqs, alpha)
        
        # Evaluate the noisy data
        test_loader_noisy = DataLoader(full_dataset, batch_size=256, collate_fn=collate_fn)
        auc_noisy = evaluate(model, test_loader_noisy, device)
        
        # Calculate robustness and print row
        robustness_score = auc_clean - auc_noisy
        print(f"{alpha:<10} | {auc_clean:<10.4f} | {auc_noisy:<10.4f} | {robustness_score:<15.4f}")
        
    print("="*50)

# THIS MUST BE AT THE VERY BOTTOM OF YOUR FILE
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="dkt")
    parser.add_argument("--dataset_name", type=str, default="ASSIST2009")
    
    # NEW: Accept a LIST of alphas instead of just one!
    # nargs='+' allows us to pass multiple numbers in the terminal
    parser.add_argument("--alphas", type=float, nargs='+', default=[0.1, 0.2, 0.3, 0.4, 0.5])
    
    args = parser.parse_args()
    main(args)