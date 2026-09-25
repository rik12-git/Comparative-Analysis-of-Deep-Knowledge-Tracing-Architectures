import os
import glob
import json
import copy
import torch
import numpy as np
import pandas as pd
import sys
from scipy.stats import linregress

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT_DIR)

from pykt.models import evaluate, load_model
from pykt.datasets.init_dataset import init_dataset4train, init_test_datasets

device = "cpu" if not torch.cuda.is_available() else "cuda"

class NoiseDataloader:
    def __init__(self, dataloader, alpha):
        self.dataloader = dataloader
        self.alpha = alpha

    def __iter__(self):
        for data in self.dataloader:
            if isinstance(data, (tuple, list)):
                dcurori = data[0]
            else:
                dcurori = data
            
            dcur = copy.copy(dcurori)
            
            if self.alpha > 0:
                rseqs = dcur["rseqs"].clone()
                shft_rseqs = dcur["shft_rseqs"].clone()
                
                batch_size, seq_len = rseqs.shape
                flip_mask = torch.rand(batch_size, seq_len + 1) < self.alpha
                
                flip_rseqs = flip_mask[:, :-1].to(rseqs.device)
                flip_shft_rseqs = flip_mask[:, 1:].to(rseqs.device)
                
                rseqs_valid = (rseqs == 0) | (rseqs == 1)
                dcur["rseqs"] = torch.where(flip_rseqs & rseqs_valid, 1 - rseqs, rseqs).to(rseqs.dtype)
                
                shft_valid = (shft_rseqs == 0) | (shft_rseqs == 1)
                dcur["shft_rseqs"] = torch.where(flip_shft_rseqs & shft_valid, 1 - shft_rseqs, shft_rseqs).to(shft_rseqs.dtype)
            
            if isinstance(data, (tuple, list)):
                yield [dcur] + list(data[1:])
            else:
                yield dcur

def main():
    alphas = [0, 0.05, 0.10, 0.20, 0.30]
    results = []

    base_dir = os.path.join(ROOT_DIR, "saved_models")
    config_file = os.path.join(ROOT_DIR, "configs", "data_config.json")
    model_types = ["dkt", "dkvmn", "sakt", "dkt+", "dkt_forget", "atdkt", "qdkt", "kqn", "deep_irt"]

    for mtype in model_types:
        search_pattern1 = os.path.join(base_dir, f"*_{mtype}_*", "config.json")
        search_pattern2 = os.path.join(base_dir, f"*_{mtype}_*", "*", "config.json")
        config_files = glob.glob(search_pattern1) + glob.glob(search_pattern2)
        
        for config_path in config_files:
            save_dir = os.path.dirname(config_path)
            with open(config_path) as fin:
                config = json.load(fin)
            
            model_config = copy.deepcopy(config["model_config"])
            for remove_item in ['use_wandb', 'learning_rate', 'add_uuid', 'l2']:
                if remove_item in model_config:
                    del model_config[remove_item]
                    
            trained_params = config["params"]
            fold = trained_params["fold"]
            model_name = trained_params["model_name"]
            dataset_name = trained_params["dataset_name"]
            emb_type = trained_params.get("emb_type", "qid")
            
            print(f"\n--- Testing {model_name.upper()} on {dataset_name} (fold {fold}) ---")
            
            if model_name in ["saint", "sakt", "atdkt"]:
                train_config = config["train_config"]
                seq_len = train_config["seq_len"]
                model_config["seq_len"] = seq_len   

            with open(config_file) as fin:
                curconfig = copy.deepcopy(json.load(fin))
                data_config = curconfig[dataset_name]
                data_config["dataset_name"] = dataset_name
                data_config["dpath"] = os.path.join(ROOT_DIR, "data", dataset_name)
                curconfig[dataset_name]["dpath"] = data_config["dpath"]
                
            # Initialize valid loader
            train_loader, valid_loader = init_dataset4train(
                dataset_name, model_name, curconfig, fold, batch_size=64
            )

            # Load model
            try:
                model = load_model(model_name, model_config, data_config, emb_type, save_dir)
                model.to(device)
            except Exception as e:
                print(f"Skipping {save_dir} due to error: {e}")
                continue
                
            aucs = []
            
            for alpha in alphas:
                noise_loader = NoiseDataloader(valid_loader, alpha)
                testauc, testacc = evaluate(model, noise_loader, model_name)
                aucs.append(testauc) 
                print(f"Alpha: {alpha:.2f} -> AUC: {testauc:.4f}")
                del noise_loader
                
            del model
            del train_loader
            del valid_loader
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            
            # Robustness Slope calculated as linear regression slope of AUCs over Alphas
            slope, intercept, r_value, p_value, std_err = linregress(alphas, aucs)
            
            base_auc = aucs[0]
            
            row = {"Model": model_name.upper(), "Dataset": dataset_name}
            for alpha, auc in zip(alphas, aucs):
                row[f"AUC(α={alpha})"] = f"{auc:.4f}"
                row[f"ΔAUC(α={alpha})"] = f"{auc - base_auc:.4f}"
            
            row["Robustness Slope"] = f"{slope:.4f}"
            results.append(row)

    print("\n\n=== Final Robustness Evaluation Table ===")
    df = pd.DataFrame(results)
    
    # Reorder columns slightly for better reading
    cols = ["Model", "Dataset"]
    for alpha in alphas:
         cols.append(f"AUC(α={alpha})")
    for alpha in alphas:
         if alpha != 0:
             cols.append(f"ΔAUC(α={alpha})")
    cols.append("Robustness Slope")
    
    df = df[[c for c in cols if c in df.columns]]
    results_dir = os.path.join(ROOT_DIR, "results", "robustness")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "noise_evaluation_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

if __name__ == "__main__":
    main()
