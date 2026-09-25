#!/bin/bash
echo "Starting batch training of highly safe KT models on assist2009..."

# Base variables
DATASET="assist2009"
WANDB_FLAG="--use_wandb 0"

echo "-----------------------------------"
echo "Training DKT+"
python wandb_dkt_plus_train.py --dataset_name $DATASET $WANDB_FLAG
echo "DKT+ training complete."
echo "-----------------------------------"

echo "Training DKT-Forget"
python wandb_dkt_forget_train.py --dataset_name $DATASET $WANDB_FLAG
echo "DKT-Forget training complete."
echo "-----------------------------------"

echo "Training ATDKT"
python wandb_atdkt_train.py --dataset_name $DATASET $WANDB_FLAG
echo "ATDKT training complete."
echo "-----------------------------------"

echo "Training qDKT"
python wandb_qdkt_train.py --dataset_name $DATASET $WANDB_FLAG
echo "qDKT training complete."
echo "-----------------------------------"

echo "Training KQN"
python wandb_kqn_train.py --dataset_name $DATASET $WANDB_FLAG
echo "KQN training complete."
echo "-----------------------------------"

echo "Training Deep-IRT"
python wandb_deep_irt_train.py --dataset_name $DATASET $WANDB_FLAG
echo "Deep-IRT training complete."
echo "-----------------------------------"

echo "Batch training pipeline fully complete!"
