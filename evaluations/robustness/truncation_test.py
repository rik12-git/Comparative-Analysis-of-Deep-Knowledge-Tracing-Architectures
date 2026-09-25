import os
import glob
import json
import copy
import torch
import numpy as np
import pandas as pd
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT_DIR)

from pykt.models import evaluate, load_model
from pykt.datasets.init_dataset import init_dataset4train

device = "cpu" if not torch.cuda.is_available() else "cuda"

class TruncationDataloader:
    def __init__(self, dataloader, k):
        self.dataloader = dataloader
        self.k = k

    def __iter__(self):
        for data in self.dataloader:
            if isinstance(data, (tuple, list)):
                dcurori = data[0]
            else:
                dcurori = data
            
            dcur = copy.copy(dcurori)
            
            if self.k != 'Full':
                k_val = int(self.k)
                
                # Clone masks to not modify original dataset in-place
                masks = dcur["masks"].clone()
                smasks = dcur["smasks"].clone()
                
                # Zero out masks beyond the k-th interaction
                if masks.shape[1] > k_val:
                    masks[:, k_val:] = 0
                if smasks.shape[1] > k_val:
                    smasks[:, k_val:] = 0
                    
                dcur["masks"] = masks
                dcur["smasks"] = smasks
            
            if isinstance(data, (tuple, list)):
                yield [dcur] + list(data[1:])
            else:
                yield dcur

def main():
    k_levels = [5, 10, 20, 50, 'Full']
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
                seq_len = config["train_config"]["seq_len"]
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
                
            aucs = {}
            row = {"Model": model_name.upper(), "Dataset": dataset_name}
            
            for k in k_levels:
                trunc_loader = TruncationDataloader(valid_loader, k)
                testauc, testacc = evaluate(model, trunc_loader, model_name)
                aucs[k] = testauc
                row[f"AUC(k={k})"] = round(testauc, 4)
                print(f"k={k} -> AUC: {testauc:.4f}")
                del trunc_loader
                
            # Calculate Learning Speeds
            # Speed from k=5 to 10
            row["Speed(5->10)"] = round((aucs[10] - aucs[5]) / (10 - 5), 4)
            # Speed from k=10 to 20
            row["Speed(10->20)"] = round((aucs[20] - aucs[10]) / (20 - 10), 4)
            # Speed from k=20 to 50
            row["Speed(20->50)"] = round((aucs[50] - aucs[20]) / (50 - 20), 4)
            
            # Saturation Gains
            for k in [5, 10, 20, 50]:
                row[f"SatGain(Full-{k})"] = round(aucs['Full'] - aucs[k], 4)
                
            results.append(row)
            
            del model
            del train_loader
            del valid_loader
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    print("\n\n=== Final Truncation Test Table ===")
    df = pd.DataFrame(results)
    
    # Organize columns
    base_cols = ["Model", "Dataset"]
    auc_cols = [f"AUC(k={k})" for k in k_levels]
    speed_cols = ["Speed(5->10)", "Speed(10->20)", "Speed(20->50)"]
    sat_cols = [f"SatGain(Full-{k})" for k in [5, 10, 20, 50]]
    
    cols = base_cols + auc_cols + speed_cols + sat_cols
    df = df[[c for c in cols if c in df.columns]]
    results_dir = os.path.join(ROOT_DIR, "results", "robustness")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "truncation_evaluation_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

if __name__ == "__main__":
    main()
