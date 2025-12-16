#!/bin/bash

# Experiment 1: Best-of-K Performance on Maze Dataset with Oracle and LLM Critics
# This script runs experiments to reproduce best-of-K performance with different verifiers

set -e

# Configuration
# Using NVIDIA API for Qwen 2.5 7B Instruct model
MODEL_CONFIG="NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG"
K_VALUES=(2)  # Different values of K to test
RESULTS_DIR="./experiment_results/maze_bestofk"

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to GPU 0
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

# Create results directory
mkdir -p "$RESULTS_DIR"

echo "=========================================="
echo "Best-of-K Experiment on Maze Dataset"
echo "Model Config: $MODEL_CONFIG"
echo "K values: ${K_VALUES[@]}"
echo "Results will be saved to: $RESULTS_DIR"
echo "=========================================="
echo ""

# Function to run experiment with oracle critic
run_oracle_experiment() {
    local k=$1
    echo "----------------------------------------"
    echo "Running Oracle Critic Experiment with K=$k"
    echo "----------------------------------------"
    
    python main.py \
        --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
        --model_config "$MODEL_CONFIG" \
        --exp_logdir "$RESULTS_DIR/oracle_k${k}" \
        --k "$k" \
        --max_concurrent 10
    
    echo "Oracle K=$k experiment completed!"
    echo ""
}

# Function to run experiment with LLM critic
run_llm_critic_experiment() {
    local k=$1
    echo "----------------------------------------"
    echo "Running LLM Critic Experiment with K=$k"
    echo "----------------------------------------"
    
    python main.py \
        --exp_config MAZE_BESTOFK_LLM_CRITIC_PIPELINE \
        --model_config "$MODEL_CONFIG" \
        --eval_model_config "$MODEL_CONFIG" \
        --exp_logdir "$RESULTS_DIR/llm_critic_k${k}" \
        --k "$k" \
        --max_concurrent 10
    
    echo "LLM Critic K=$k experiment completed!"
    echo ""
}

# Run experiments for different K values
echo "Starting Oracle Critic Experiments..."
echo "======================================"
for k in "${K_VALUES[@]}"; do
    run_oracle_experiment "$k"
done

echo "Starting LLM Critic Experiments..."
echo "======================================"
for k in "${K_VALUES[@]}"; do
    run_llm_critic_experiment "$k"
done

# Generate summary report
echo "=========================================="
echo "Generating Summary Report"
echo "=========================================="

python << 'EOF'
import os
import json
import pandas as pd
from pathlib import Path

results_dir = Path("./experiment_results/maze_bestofk")
k_values = [1, 3, 5, 10]

summary_data = []

# Collect results from oracle experiments
for k in k_values:
    # Pass@1 (average)
    pass1_file = results_dir / f"oracle_k{k}" / "oracle_eval_report" / "Oracle_AveragePass1.json"
    if pass1_file.exists():
        with open(pass1_file, 'r') as f:
            pass1_data = json.load(f)
            pass1_acc = pass1_data.get('mean', 0)
            pass1_std = pass1_data.get('std', 0)
    else:
        pass1_acc, pass1_std = 0, 0
    
    # Best-of-K
    bestofk_file = results_dir / f"oracle_k{k}" / f"bestof{k}_eval_report" / f"Oracle_BestOf{k}.json"
    if bestofk_file.exists():
        with open(bestofk_file, 'r') as f:
            bestofk_data = json.load(f)
            bestofk_acc = bestofk_data.get('mean', 0)
    else:
        bestofk_acc = 0
    
    # Majority Vote
    mv_file = results_dir / f"oracle_k{k}" / "majorityvote_eval_report" / f"Oracle_MajorityVote_K{k}.json"
    if mv_file.exists():
        with open(mv_file, 'r') as f:
            mv_data = json.load(f)
            mv_acc = mv_data.get('correct', 0) / max(mv_data.get('total', 1), 1) if 'correct' in mv_data else mv_data.get('mean', 0)
    else:
        mv_acc = 0
    
    summary_data.append({
        'Verifier': 'Oracle (Ground Truth)',
        'K': k,
        'Pass@1 (mean ± std)': f"{pass1_acc:.4f} ± {pass1_std:.4f}",
        'Best-of-K Accuracy': f"{bestofk_acc:.4f}",
        'Majority Vote Accuracy': f"{mv_acc:.4f}"
    })

# Collect results from LLM critic experiments
for k in k_values:
    # Average critic score
    avg_critic_file = results_dir / f"llm_critic_k{k}" / f"bestof{k}_critic_eval_report" / "LLMCritic_AverageCriticScore.json"
    if avg_critic_file.exists():
        with open(avg_critic_file, 'r') as f:
            avg_critic_data = json.load(f)
            avg_critic_score = avg_critic_data.get('mean', 0)
    else:
        avg_critic_score = 0
    
    # Best-of-K (ground truth accuracy)
    bestofk_file = results_dir / f"llm_critic_k{k}" / "gt_eval_bestofk" / f"LLMCritic_BestOf{k}_GroundTruthAccuracy.json"
    if bestofk_file.exists():
        with open(bestofk_file, 'r') as f:
            bestofk_data = json.load(f)
            bestofk_acc = bestofk_data.get('correct', 0) / max(bestofk_data.get('total', 1), 1) if 'correct' in bestofk_data else bestofk_data.get('mean', 0)
    else:
        bestofk_acc = 0
    
    # Majority Vote
    mv_file = results_dir / f"llm_critic_k{k}" / "majorityvote_eval_report" / f"LLMCritic_MajorityVote_K{k}.json"
    if mv_file.exists():
        with open(mv_file, 'r') as f:
            mv_data = json.load(f)
            mv_acc = mv_data.get('correct', 0) / max(mv_data.get('total', 1), 1) if 'correct' in mv_data else mv_data.get('mean', 0)
    else:
        mv_acc = 0
    
    summary_data.append({
        'Verifier': 'LLM (Qwen3-7B)',
        'K': k,
        'Pass@1 (mean ± std)': f"{avg_critic_score:.4f} (critic score)",
        'Best-of-K Accuracy': f"{bestofk_acc:.4f}",
        'Majority Vote Accuracy': f"{mv_acc:.4f}"
    })

# Create summary DataFrame and save
df = pd.DataFrame(summary_data)
summary_file = results_dir / "experiment_summary.csv"
df.to_csv(summary_file, index=False)

print("\n" + "="*80)
print("EXPERIMENT SUMMARY")
print("="*80)
print(df.to_string(index=False))
print("="*80)
print(f"\nSummary saved to: {summary_file}")
print("\nKey Findings:")
print("1. Pass@1: Average accuracy across K independent samples")
print("2. Best-of-K: Maximum accuracy when selecting best answer from K samples")
print("3. Majority Vote: Accuracy when using majority voting across K samples")
print("="*80)

EOF

echo ""
echo "=========================================="
echo "All Experiments Completed!"
echo "Results saved in: $RESULTS_DIR"
echo "=========================================="
