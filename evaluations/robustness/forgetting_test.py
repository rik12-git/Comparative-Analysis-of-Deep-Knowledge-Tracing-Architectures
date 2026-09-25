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
from pykt.datasets.init_dataset import init_dataset4train

device = "cpu" if not torch.cuda.is_available() else "cuda"

class ForgettingDataloader:
    def __init__(self, dataloader, g):
        self.dataloader = dataloader
        self.g = g

    def __iter__(self):
        for data in self.dataloader:
            if isinstance(data, (tuple, list)):
                dcurori = data[0]
            else:
                dcurori = data
            
            dcur = copy.copy(dcurori)
            batch_size, seq_len = dcur["masks"].shape
            
            # We will construct new tensors to replace the old ones
            for key in ["masks", "smasks", "qseqs", "cseqs", "rseqs", "shft_qseqs", "shft_cseqs", "shft_rseqs"]:
                if key in dcur:
                    dcur[key] = dcur[key].clone()
            
            dcur["smasks"] = torch.zeros_like(dcur["smasks"])
                    
            for b in range(batch_size):
                valid_indices = torch.nonzero(dcur["masks"][b]).squeeze(-1)
                if len(valid_indices) == 0:
                    continue
                    
                L = valid_indices[-1].item() + 1
                if L < 2:
                    continue # Cannot evaluate gap if seq is too short
                    
                new_len = L + self.g
                
                # Retrieve original valid items
                cur_q = dcur["qseqs"][b, :L].clone() if "qseqs" in dcur else None
                cur_c = dcur["cseqs"][b, :L].clone()
                cur_r = dcur["rseqs"][b, :L].clone()
                
                shft_q = dcur["shft_qseqs"][b, :L].clone() if "shft_qseqs" in dcur else None
                shft_c = dcur["shft_cseqs"][b, :L].clone()
                shft_r = dcur["shft_rseqs"][b, :L].clone()
                
                # Construct gap inserts
                pad_q = torch.zeros(self.g, dtype=cur_c.dtype) if cur_q is not None else None
                pad_c = torch.zeros(self.g, dtype=cur_c.dtype)
                pad_r = torch.zeros(self.g, dtype=cur_r.dtype)
                
                # Apply gap logic:
                # cseq/rseq inputs get zero-padded at the end
                c_new = torch.cat([cur_c, pad_c])
                r_new = torch.cat([cur_r, pad_r])
                if cur_q is not None:
                    q_new = torch.cat([cur_q, pad_q])
                
                # shft targets get padded BEFORE the final element
                cshft_new = torch.cat([shft_c[:L-1], pad_c, shft_c[L-1:]])
                rshft_new = torch.cat([shft_r[:L-1], pad_r, shft_r[L-1:]])
                if shft_q is not None:
                    qshft_new = torch.cat([shft_q[:L-1], pad_q, shft_q[L-1:]])
                    
                # New masks
                m_new = torch.ones(new_len, dtype=dcur["masks"].dtype)
                sm_new = torch.zeros(new_len, dtype=dcur["masks"].dtype)
                sm_new[-1] = 1 # Only evaluate at the final target!
                
                # Fit back into seq_len
                start_idx = max(0, new_len - seq_len)
                
                # Trim from left if needed
                c_trim = c_new[start_idx:]
                r_trim = r_new[start_idx:]
                cshft_trim = cshft_new[start_idx:]
                rshft_trim = rshft_new[start_idx:]
                m_trim = m_new[start_idx:]
                sm_trim = sm_new[start_idx:]
                if cur_q is not None:
                    q_trim = q_new[start_idx:]
                    qshft_trim = qshft_new[start_idx:]
                
                actual_len = len(c_trim)
                
                # Place back into batch
                # Zero out or reset first
                dcur["cseqs"][b] = 0
                dcur["rseqs"][b] = 0
                dcur["shft_cseqs"][b] = 0
                dcur["shft_rseqs"][b] = 0
                dcur["masks"][b] = 0
                dcur["smasks"][b] = 0
                
                dcur["cseqs"][b, :actual_len] = c_trim
                dcur["rseqs"][b, :actual_len] = r_trim
                dcur["shft_cseqs"][b, :actual_len] = cshft_trim
                dcur["shft_rseqs"][b, :actual_len] = rshft_trim
                dcur["masks"][b, :actual_len] = m_trim
                dcur["smasks"][b, :actual_len] = sm_trim
                
                if cur_q is not None:
                    dcur["qseqs"][b] = 0
                    dcur["shft_qseqs"][b] = 0
                    dcur["qseqs"][b, :actual_len] = q_trim
                    dcur["shft_qseqs"][b, :actual_len] = qshft_trim
                    
            if isinstance(data, (tuple, list)):
                yield [dcur] + list(data[1:])
            else:
                yield dcur

def main():
    gaps = [0, 5, 10, 20, 40, 80]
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
            
            print(f"\n--- Testing Forgetting in {model_name.upper()} on {dataset_name} (fold {fold}) ---")
            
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
                
            aucs = {}
            row = {"Model": model_name.upper(), "Dataset": dataset_name}
            
            for g in gaps:
                forgetting_loader = ForgettingDataloader(valid_loader, g)
                
                # Check evaluate output format: evaluate(model, test_loader, model_name) returns (auc, acc) typically but can fail if predictions are purely uniform
                try:
                    testauc, testacc = evaluate(model, forgetting_loader, model_name)
                except Exception as e:
                    print(f"Error evaluating g={g}: {e}")
                    testauc = np.nan
                    
                aucs[g] = testauc
                row[f"AUC(g={g})"] = round(testauc, 4) if not np.isnan(testauc) else "NaN"
                print(f"g={g} -> AUC: {testauc:.4f}")
                del forgetting_loader
                
            # Forgetting Drop & FS Slope (Linear Regression slope over gaps vs AUCs)
            valid_gaps = [g for g in gaps if not np.isnan(aucs[g])]
            valid_aucs = [aucs[g] for g in valid_gaps]
            
            if len(valid_gaps) > 1:
                slope, intercept, r_value, p_value, std_err = linregress(valid_gaps, valid_aucs)
                # Ensure we have g=0 mapping
                if 0 in valid_gaps:
                    for g in valid_gaps:
                        row[f"Drop(g={g})"] = round(aucs[0] - aucs[g], 4)
                
                row["FS Slope (ΔAUC/Δg)"] = f"{slope:.6f}"
            else:
                row["FS Slope (ΔAUC/Δg)"] = "NaN"
                
            results.append(row)
            
            del model
            del train_loader
            del valid_loader
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    print("\n\n=== Final Forgetting Test Table ===")
    df = pd.DataFrame(results)
    
    # Organize columns
    base_cols = ["Model", "Dataset"]
    auc_cols = [f"AUC(g={g})" for g in gaps]
    drop_cols = [f"Drop(g={g})" for g in gaps if g > 0]
    final_cols = base_cols + auc_cols + drop_cols + ["FS Slope (ΔAUC/Δg)"]
    
    df = df[[c for c in final_cols if c in df.columns]]
    results_dir = os.path.join(ROOT_DIR, "results", "robustness")
    os.makedirs(results_dir, exist_ok=True)
    out_csv = os.path.join(results_dir, "forgetting_evaluation_results.csv")
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

if __name__ == "__main__":
    main()
