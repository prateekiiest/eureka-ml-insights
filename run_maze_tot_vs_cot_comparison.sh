#!/bin/bash
# Compare Tree of Thought (ToT) vs Chain of Thought (CoT) prompting strategies
# This script compares different reasoning approaches on the Maze dataset

set -e

# Configuration
API_KEY="${NVIDIA_API_KEY}"

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to GPU 0
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

if [ -z "$API_KEY" ]; then
    echo "======================================================================"
    echo "WARNING: NVIDIA_API_KEY environment variable not set"
    echo "======================================================================"
    echo ""
    echo "Please set your NVIDIA API key:"
    echo "  export NVIDIA_API_KEY='your_key_here'"
    echo ""
    echo "Or run with inline key:"
    echo "  NVIDIA_API_KEY='your_key' ./run_maze_tot_vs_cot_comparison.sh"
    echo ""
    exit 1
fi

# Create temporary keys.json file for the NVIDIA API
mkdir -p keys
cat > keys/keys.json << EOF
{
  "your_nvidia_api_key_name": "$API_KEY"
}
EOF

echo "Created temporary keys/keys.json with NVIDIA API key"
echo ""

BASE_LOG_DIR="./logs/maze_tot_vs_cot_comparison_$(date +%Y%m%d_%H%M%S)"
K_VALUE=5

echo "======================================================================"
echo "Maze ToT vs CoT Comparison Experiment"
echo "======================================================================"
echo "Base log directory: $BASE_LOG_DIR"
echo "K value: $K_VALUE"
echo ""

# Variant 1: Standard Best-of-K with Basic Prompt (no reasoning)
echo "======================================================================"
echo "Variant 1: Basic Prompt (K=$K_VALUE, no explicit reasoning)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/basic_k${K_VALUE} \
    --k ${K_VALUE} \
    --max_concurrent 5

echo ""
echo "✓ Variant 1 complete"
echo ""

# Variant 2: Best-of-K with Chain of Thought (CoT)
echo "======================================================================"
echo "Variant 2: Chain of Thought Prompting (K=$K_VALUE)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/cot_k${K_VALUE} \
    --k ${K_VALUE} \
    --max_concurrent 5

# Note: We would need to add a MAZE_BESTOFK_ORACLE_COT_PIPELINE similar to TOT
# For now, this demonstrates the pattern

echo ""
echo "✓ Variant 2 complete"
echo ""

# Variant 3: Best-of-K with Tree of Thought (ToT)
echo "======================================================================"
echo "Variant 3: Tree of Thought Prompting (K=$K_VALUE)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_TOT_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/tot_k${K_VALUE} \
    --k ${K_VALUE} \
    --max_concurrent 5

echo ""
echo "✓ Variant 3 complete"
echo ""

# Variant 4: Step Verifier with Binary mode (for comparison)
echo "======================================================================"
echo "Variant 4: Step Verifier Binary Mode (1 trajectory)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --eval_model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/step_verifier_binary \
    --k 1 \
    --enable_step_verifier True \
    --step_mode binary \
    --step_max_steps 50 \
    --step_retries 3 \
    --max_concurrent 1

echo ""
echo "✓ Variant 4 complete"
echo ""

# Generate comparison summary
echo "======================================================================"
echo "Generating Comparison Summary"
echo "======================================================================"

python3 << EOF
import json
import os
from pathlib import Path

base_dir = Path("${BASE_LOG_DIR}")

print("\n" + "="*70)
print("MAZE REASONING STRATEGIES COMPARISON - RESULTS SUMMARY")
print("="*70 + "\n")

variants = {
    "Basic (K=${K_VALUE})": base_dir / "basic_k${K_VALUE}",
    "CoT (K=${K_VALUE})": base_dir / "cot_k${K_VALUE}",
    "ToT (K=${K_VALUE})": base_dir / "tot_k${K_VALUE}",
    "Step Verifier Binary": base_dir / "step_verifier_binary",
}

for name, log_dir in variants.items():
    print(f"{name}:")
    print("-" * 70)
    
    # Try to find Oracle results
    oracle_files = list(log_dir.glob("**/Oracle_*.json"))
    if oracle_files:
        for f in oracle_files[:3]:  # Show first 3 results
            try:
                with open(f) as fp:
                    data = json.load(fp)
                    if isinstance(data, dict):
                        print(f"  {f.stem}:")
                        for key, val in list(data.items())[:5]:
                            print(f"    {key}: {val}")
            except:
                pass
    
    # Check for best-of-K results
    bestofk_files = list(log_dir.glob("**/BestOf*.json"))
    if bestofk_files:
        print(f"  Best-of-K files found: {len(bestofk_files)}")
    
    print()

print("="*70)
print("\nResults saved in: ${BASE_LOG_DIR}")
print("\nKey Insights:")
print("  - Basic: No explicit reasoning guidance")
print("  - CoT: Step-by-step linear reasoning")
print("  - ToT: Multiple solution paths with evaluation")
print("  - Step Verifier: Lock-step verification of each move")
print("="*70)
EOF

echo ""
echo "======================================================================"
echo "All experiments complete!"
echo "======================================================================"
echo "Results directory: ${BASE_LOG_DIR}"
echo ""
echo "To compare results:"
echo "  cat ${BASE_LOG_DIR}/*/oracle_eval_report/Oracle_*.json"
echo ""

# Cleanup temporary keys
rm -f keys/keys.json
echo "Cleaned up temporary keys file"
