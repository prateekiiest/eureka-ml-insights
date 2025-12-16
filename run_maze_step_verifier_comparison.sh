#!/bin/bash
# Run Maze Best-of-K experiment with Step Verifier comparison
# This script runs three variants:
# 1. Standard Best-of-K (K=2, parallel sampling)
# 2. Step Verifier Binary mode (1 trajectory with binary validation)
# 3. Step Verifier Detailed mode (1 trajectory with detailed feedback)

set -e

# Configuration
# Note: We'll pass model parameters directly via command line instead of using a predefined config
MODEL_NAME="qwen/qwen2.5-7b-instruct"
API_BASE="https://integrate.api.nvidia.com/v1"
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
    echo "  NVIDIA_API_KEY='your_key' ./run_maze_step_verifier_comparison.sh"
    echo ""
    echo "You can also edit this script and set API_KEY directly."
    echo "======================================================================"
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

EXPERIMENT="MAZE_BESTOFK_ORACLE_PIPELINE"
BASE_LOG_DIR="./logs/maze_step_verifier_comparison_$(date +%Y%m%d_%H%M%S)"

echo "======================================================================"
echo "Maze Step Verifier Comparison Experiment"
echo "======================================================================"
echo "Model: $MODEL_NAME"
echo "API: $API_BASE"
echo "Base log directory: $BASE_LOG_DIR"
echo ""

# Variant 1: Standard Best-of-K (K=2, no step verifier)
echo "======================================================================"
echo "Variant 1: Standard Best-of-K (K=2, parallel sampling)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/bestof_k2 \
    --k 2 \
    --max_concurrent 5

echo ""
echo "✓ Variant 1 complete"
echo ""

# Variant 1b: Standard Best-of-K (K=4)
echo "======================================================================"
echo "Variant 1b: Standard Best-of-K (K=4, parallel sampling)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/bestof_k4 \
    --k 4 \
    --max_concurrent 5

echo ""
echo "✓ Variant 1b complete"
echo ""

# Variant 1c: Standard Best-of-K (K=8)
echo "======================================================================"
echo "Variant 1c: Standard Best-of-K (K=8, parallel sampling)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/bestof_k8 \
    --k 8 \
    --max_concurrent 5

echo ""
echo "✓ Variant 1c complete"
echo ""

# Variant 5: Step Verifier Binary mode
echo "======================================================================"
echo "Variant 5: Step Verifier Binary Mode (1 trajectory, binary validation)"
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
echo "✓ Variant 5 complete"
echo ""

# Variant 6: Step Verifier Detailed mode
echo "======================================================================"
echo "Variant 6: Step Verifier Detailed Mode (1 trajectory, detailed feedback)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --eval_model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/step_verifier_detailed \
    --k 1 \
    --enable_step_verifier True \
    --step_mode detailed \
    --step_max_steps 50 \
    --step_retries 3 \
    --max_concurrent 1

echo ""
echo "✓ Variant 6 complete"
echo ""

# Variant 4: Best-of-K with Tree of Thought (ToT, K=2)
echo "======================================================================"
echo "Variant 4: Tree of Thought Prompting (K=2, parallel sampling)"
echo "======================================================================"
python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_TOT_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir ${BASE_LOG_DIR}/tot_k2 \
    --k 2 \
    --max_concurrent 5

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
print("MAZE STEP VERIFIER COMPARISON - RESULTS SUMMARY")
print("="*70 + "\n")

variants = {
    "Best-of-K (K=2)": base_dir / "bestof_k2",
    "Best-of-K (K=4)": base_dir / "bestof_k4",
    "Best-of-K (K=8)": base_dir / "bestof_k8",
    "ToT (K=2)": base_dir / "tot_k2",
    "Step Verifier Binary": base_dir / "step_verifier_binary",
    "Step Verifier Detailed": base_dir / "step_verifier_detailed",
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
    
    # Check step verifier output if applicable
    step_verifier_file = log_dir / "step_verifier" / "inference_result_stepverified.jsonl"
    if step_verifier_file.exists():
        try:
            with open(step_verifier_file) as fp:
                lines = fp.readlines()
                total = len(lines)
                valid = sum(1 for line in lines if '"is_valid": true' in line)
                print(f"  Step Verifier Results:")
                print(f"    Total trajectories: {total}")
                print(f"    Valid trajectories: {valid} ({valid/total*100:.1f}%)")
                print(f"    Invalid trajectories: {total-valid} ({(total-valid)/total*100:.1f}%)")
        except Exception as e:
            print(f"  Step verifier file found but could not parse: {e}")
    
    print()

print("="*70)
print("\nResults saved in: ${BASE_LOG_DIR}")
print("\nTo view detailed results:")
print(f"  ls -R ${BASE_LOG_DIR}")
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
echo "  cat ${BASE_LOG_DIR}/*/step_verifier/inference_result_stepverified.jsonl | head"
echo ""
