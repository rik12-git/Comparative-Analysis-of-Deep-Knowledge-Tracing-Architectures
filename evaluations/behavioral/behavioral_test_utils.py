"""
Shared utilities for behavioral testing of KT models.
Provides model discovery, loading, and unified prediction functions.
"""

import os
import sys
import glob
import json
import copy
import torch
import numpy as np
import pandas as pd
from torch.nn.functional import one_hot

# Add project root to path for pykt imports
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT_DIR)

from pykt.models import load_model
from pykt.datasets.init_dataset import init_dataset4train
from pykt.config import que_type_models

device = "cpu" if not torch.cuda.is_available() else "cuda"

DEFAULT_SAVED_MODELS_DIR = os.path.join(ROOT_DIR, "saved_models")
DEFAULT_CONFIG_PATH = os.path.join(ROOT_DIR, "configs", "data_config.json")
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "behavioral")
PLOTS_DIR = os.path.join(ROOT_DIR, "results", "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Model discovery & loading
# ---------------------------------------------------------------------------

def discover_models(base_dir=None):
    """Auto-discover all saved models and return their configs."""
    if base_dir is None:
        base_dir = DEFAULT_SAVED_MODELS_DIR
    model_types = [
        "dkt", "dkvmn", "sakt", "dkt+", "atdkt", "qdkt", "kqn", "deep_irt",
    ]
    models_info = []
    for mtype in model_types:
        patterns = [
            os.path.join(base_dir, f"*_{mtype}_*", "config.json"),
            os.path.join(base_dir, f"*_{mtype}_*", "*", "config.json"),
        ]
        config_files = []
        for pat in patterns:
            config_files.extend(glob.glob(pat))

        for config_path in config_files:
            save_dir = os.path.dirname(config_path)
            with open(config_path) as f:
                config = json.load(f)

            model_config = copy.deepcopy(config["model_config"])
            for key in ["use_wandb", "learning_rate", "add_uuid", "l2"]:
                model_config.pop(key, None)

            params = config["params"]
            info = {
                "save_dir": save_dir,
                "model_config": model_config,
                "data_config": config.get("data_config", {}),
                "train_config": config.get("train_config", {}),
                "model_name": params["model_name"],
                "dataset_name": params["dataset_name"],
                "fold": params["fold"],
                "emb_type": params.get("emb_type", "qid"),
            }
            # Inject seq_len for attention-based models
            if info["model_name"] in ["saint", "sakt", "atdkt"]:
                info["model_config"]["seq_len"] = info["train_config"].get("seq_len", 200)
            models_info.append(info)

    # Deduplicate: keep only the first per (model_name, dataset_name)
    seen = set()
    deduped = []
    for info in models_info:
        key = (info["model_name"], info["dataset_name"])
        if key not in seen:
            seen.add(key)
            deduped.append(info)
    return deduped


def load_trained_model(info, config_path=None):
    """Load a trained model from its info dict."""
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        full_data_config = json.load(f)

    data_config = copy.deepcopy(full_data_config[info["dataset_name"]])
    data_config["dataset_name"] = info["dataset_name"]
    data_config["dpath"] = os.path.join(ROOT_DIR, "data", info["dataset_name"])
    full_data_config[info["dataset_name"]]["dpath"] = data_config["dpath"]

    model = load_model(
        info["model_name"],
        info["model_config"],
        data_config,
        info["emb_type"],
        info["save_dir"],
    )
    model.to(device)
    # QueBaseModel subclasses (qdkt, etc.) override train(); use model.model.eval()
    if hasattr(model, 'model') and info["model_name"] in que_type_models:
        model.model.eval()
    else:
        model.eval()
    return model, data_config, full_data_config


def get_validation_loader(info, full_data_config, batch_size=64):
    """Return (train_loader, valid_loader) for the model's dataset/fold."""
    cfg = copy.deepcopy(full_data_config)
    cfg[info["dataset_name"]]["dpath"] = os.path.join(ROOT_DIR, "data", info["dataset_name"])
    train_loader, valid_loader = init_dataset4train(
        info["dataset_name"],
        info["model_name"],
        cfg,
        info["fold"],
        batch_size=batch_size,
    )
    return train_loader, valid_loader


# ---------------------------------------------------------------------------
# Sequence prediction helpers
# ---------------------------------------------------------------------------

def _build_dcur(c_seq, r_seq, q_seq=None):
    """
    Build a dcur dict from raw 1-D tensors (single sequence, no batch dim).
    c_seq, r_seq: 1-D LongTensor / FloatTensor of length L.
    Returns dcur with batch dim 1 and seq_len = L-1.
    """
    L = len(c_seq)
    c_seq = c_seq.long().to(device)
    r_seq = r_seq.float().to(device)
    if q_seq is not None:
        q_seq = q_seq.long().to(device)
    else:
        q_seq = c_seq.clone()

    masks = torch.ones(L - 1, dtype=torch.bool, device=device)
    smasks = torch.ones(L - 1, dtype=torch.bool, device=device)

    dcur = {
        "cseqs": c_seq[:-1].unsqueeze(0),
        "rseqs": r_seq[:-1].unsqueeze(0),
        "qseqs": q_seq[:-1].unsqueeze(0),
        "shft_cseqs": c_seq[1:].unsqueeze(0),
        "shft_rseqs": r_seq[1:].unsqueeze(0),
        "shft_qseqs": q_seq[1:].unsqueeze(0),
        "masks": masks.unsqueeze(0),
        "smasks": smasks.unsqueeze(0),
    }
    # Add dummy tseqs / utseqs expected by some models
    dcur["tseqs"] = torch.zeros_like(dcur["cseqs"])
    dcur["shft_tseqs"] = torch.zeros_like(dcur["shft_cseqs"])
    return dcur


def get_sequence_predictions(model, model_name, c_seq, r_seq, q_seq=None):
    """
    Run model on a single sequence and return per-step predictions.

    Args:
        model: trained model (already on device, eval mode)
        model_name: str
        c_seq: 1-D tensor of concept IDs, length L
        r_seq: 1-D tensor of responses (0/1), length L
        q_seq: 1-D tensor of question IDs (optional; defaults to c_seq)

    Returns:
        preds: 1-D numpy array of length L-1.
               preds[t] = P(r_{t+1}=1 | x_0..x_t, q_{t+1})
    """
    c_seq = torch.as_tensor(c_seq, dtype=torch.long, device=device)
    r_seq = torch.as_tensor(r_seq, dtype=torch.float, device=device)
    if q_seq is not None:
        q_seq = torch.as_tensor(q_seq, dtype=torch.long, device=device)
    else:
        q_seq = c_seq.clone()

    L = len(c_seq)
    if L < 2:
        return np.array([])

    dcur = _build_dcur(c_seq, r_seq, q_seq)
    q = dcur["qseqs"]
    c = dcur["cseqs"]
    r = dcur["rseqs"]
    qshft = dcur["shft_qseqs"]
    cshft = dcur["shft_cseqs"]

    with torch.no_grad():
        if model_name in ["dkt", "dkt+"]:
            y = model(c.long(), r.long())  # (1, L-1, num_c)
            y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)  # (1, L-1)

        elif model_name in ["dkvmn", "deep_irt"]:
            cc = torch.cat((c[:, 0:1], cshft), dim=1)
            cr = torch.cat((r[:, 0:1], dcur["shft_rseqs"]), dim=1)
            y = model(cc.long(), cr.long())
            if y.dim() == 3:
                y = y.squeeze(-1)
            y = y[:, 1:]  # (1, L-1)

        elif model_name in ["kqn", "sakt"]:
            y = model(c.long(), r.long(), cshft.long())  # (1, L-1)

        elif model_name == "atdkt":
            y = model(dcur)
            y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)

        elif model_name == "qdkt":
            # QDKT uses QueBaseModel interface
            data_new = model.batch_to_device(dcur, process=True)
            outputs = model.model(
                data_new["cq"].long(),
                data_new["cc"],
                data_new["cr"].long(),
                data=data_new,
            )
            y = outputs["y"]  # (1, L-1)

        else:
            # Fallback: try DKT-style
            y = model(c.long(), r.long())
            if y.dim() == 3 and y.shape[-1] > 1:
                y = (y * one_hot(cshft.long(), model.num_c)).sum(-1)
            elif y.dim() == 3:
                y = y.squeeze(-1)

    return y.squeeze(0).detach().cpu().numpy()


def get_full_concept_predictions(model, model_name, c_seq, r_seq, q_seq=None):
    """
    For models that output full concept vectors (DKT, DKT+, ATDKT),
    return the full (L-1, num_c) prediction matrix.

    For other models, returns None.
    """
    if model_name not in ["dkt", "dkt+", "atdkt"]:
        return None

    c_seq = torch.as_tensor(c_seq, dtype=torch.long, device=device)
    r_seq = torch.as_tensor(r_seq, dtype=torch.float, device=device)
    if q_seq is not None:
        q_seq = torch.as_tensor(q_seq, dtype=torch.long, device=device)
    else:
        q_seq = c_seq.clone()

    L = len(c_seq)
    if L < 2:
        return None

    dcur = _build_dcur(c_seq, r_seq, q_seq)
    c = dcur["cseqs"]
    r = dcur["rseqs"]

    with torch.no_grad():
        if model_name in ["dkt", "dkt+"]:
            y = model(c.long(), r.long())  # (1, L-1, num_c)
        elif model_name == "atdkt":
            y = model(dcur)  # (1, L-1, num_c)

    return y.squeeze(0).detach().cpu().numpy()  # (L-1, num_c)


def get_concept_prediction_at_step(model, model_name, c_seq, r_seq,
                                    probe_concept, q_seq=None):
    """
    Get the model's prediction for a specific probe_concept at every step.
    Works for all model types.

    Returns: 1-D array of length L-1.
    """
    # For models with full output
    full = get_full_concept_predictions(model, model_name, c_seq, r_seq, q_seq)
    if full is not None:
        return full[:, probe_concept]

    # For other models, construct a sequence where cshft = probe_concept
    c_seq = torch.as_tensor(c_seq, dtype=torch.long, device=device)
    r_seq = torch.as_tensor(r_seq, dtype=torch.float, device=device)
    L = len(c_seq)
    if L < 2:
        return np.array([])

    c_input = c_seq[:-1].unsqueeze(0)
    r_input = r_seq[:-1].unsqueeze(0)
    probe = torch.full((1, L - 1), probe_concept, dtype=torch.long, device=device)

    with torch.no_grad():
        if model_name in ["dkvmn", "deep_irt"]:
            cc = torch.cat((c_input[:, 0:1], probe), dim=1)
            cr = torch.cat((r_input[:, 0:1], torch.zeros(1, L - 1, device=device)), dim=1)
            y = model(cc.long(), cr.long())
            if y.dim() == 3:
                y = y.squeeze(-1)
            y = y[:, 1:]
        elif model_name in ["kqn", "sakt"]:
            y = model(c_input.long(), r_input.long(), probe.long())
        else:
            return np.array([])

    return y.squeeze(0).detach().cpu().numpy()


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def extract_sequences_from_batch(dcur):
    """
    Extract individual sequences from a batch dcur dict.
    Returns list of (c_seq, r_seq, q_seq, valid_len) tuples.
    """
    masks = dcur["masks"]
    batch_size = masks.shape[0]
    sequences = []
    for b in range(batch_size):
        m = masks[b]
        valid = m.sum().item()
        if valid < 2:
            continue
        # Reconstruct full sequence from input + shifted
        c_input = dcur["cseqs"][b, :valid]
        c_shift = dcur["shft_cseqs"][b, :valid]
        r_input = dcur["rseqs"][b, :valid]
        r_shift = dcur["shft_rseqs"][b, :valid]
        q_input = dcur["qseqs"][b, :valid]
        q_shift = dcur["shft_qseqs"][b, :valid]

        # Full sequence: [c_input[0], c_shift[0], c_shift[1], ...]
        c_full = torch.cat([c_input[0:1], c_shift])
        r_full = torch.cat([r_input[0:1], r_shift])
        q_full = torch.cat([q_input[0:1], q_shift])
        sequences.append((c_full, r_full, q_full, valid + 1))
    return sequences


def compute_global_concept_correctness(data_config):
    """
    Compute the global correctness rate for each concept from training data.
    Returns dict: concept_id -> correctness_rate
    """
    train_file = os.path.join(data_config["dpath"], data_config["train_valid_original_file"])
    df = pd.read_csv(train_file)

    concept_correct = {}
    concept_total = {}
    for _, row in df.iterrows():
        concepts = [int(x) for x in str(row["concepts"]).split(",") if x.strip() != "-1"]
        responses = [int(x) for x in str(row["responses"]).split(",") if x.strip() != "-1"]
        for c_val, r_val in zip(concepts, responses):
            concept_correct[c_val] = concept_correct.get(c_val, 0) + r_val
            concept_total[c_val] = concept_total.get(c_val, 0) + 1

    rates = {}
    for c_val in concept_total:
        rates[c_val] = concept_correct[c_val] / concept_total[c_val]
    return rates


def compute_global_question_correctness(data_config):
    """
    Compute the global correctness rate for each question from training data.
    Returns dict: question_id -> correctness_rate, and question_id -> count
    """
    train_file = os.path.join(data_config["dpath"], data_config["train_valid_original_file"])
    df = pd.read_csv(train_file)

    q_correct = {}
    q_total = {}
    for _, row in df.iterrows():
        if "questions" not in row or pd.isna(row["questions"]):
            continue
        questions = [int(x) for x in str(row["questions"]).split(",") if x.strip() != "-1"]
        responses = [int(x) for x in str(row["responses"]).split(",") if x.strip() != "-1"]
        for q_val, r_val in zip(questions, responses):
            q_correct[q_val] = q_correct.get(q_val, 0) + r_val
            q_total[q_val] = q_total.get(q_val, 0) + 1

    rates = {}
    for q_val in q_total:
        rates[q_val] = q_correct[q_val] / q_total[q_val]
    return rates, q_total


def get_top_concepts(data_config, top_k=200):
    """Get top-k most frequent concepts."""
    train_file = os.path.join(data_config["dpath"], data_config["train_valid_original_file"])
    df = pd.read_csv(train_file)

    concept_count = {}
    for _, row in df.iterrows():
        concepts = [int(x) for x in str(row["concepts"]).split(",") if x.strip() != "-1"]
        for c_val in concepts:
            concept_count[c_val] = concept_count.get(c_val, 0) + 1

    sorted_concepts = sorted(concept_count.items(), key=lambda x: x[1], reverse=True)
    return [c for c, _ in sorted_concepts[:top_k]]
