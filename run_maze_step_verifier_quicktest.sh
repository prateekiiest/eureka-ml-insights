#!/bin/bash
# Quick test of Step Verifier on a small sample
# This runs with NVIDIA API on just a few samples to verify functionality

set -e

echo "======================================================================"
echo "Step Verifier Quick Test"
echo "======================================================================"
echo ""

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to GPU 0
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

# Check for API key
if [ -z "$NVIDIA_API_KEY" ]; then
    echo "Please set NVIDIA_API_KEY environment variable:"
    echo "  export NVIDIA_API_KEY='your_key_here'"
    echo ""
    echo "Or run with: NVIDIA_API_KEY='your_key' ./run_maze_step_verifier_quicktest.sh"
    exit 1
fi

# Create temporary keys.json file
mkdir -p keys
cat > keys/keys.json << EOF
{
  "your_nvidia_api_key_name": "$NVIDIA_API_KEY"
}
EOF

TEST_LOG_DIR="./logs/step_verifier_quicktest_$(date +%Y%m%d_%H%M%S)"

echo "Test log directory: $TEST_LOG_DIR"
echo ""
echo "Running step verifier with binary mode on small sample..."
echo ""

python main.py \
    --exp_config MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG \
    --exp_logdir $TEST_LOG_DIR \
    --k 1 \
    --enable_step_verifier True \
    --step_mode binary \
    --step_max_steps 30 \
    --step_retries 2 \
    --max_concurrent 1

echo ""
echo "======================================================================"
echo "Test complete!"
echo "======================================================================"
echo ""

# Show results
if [ -f "$TEST_LOG_DIR/step_verifier/inference_result_stepverified.jsonl" ]; then
    echo "Step Verifier Results:"
    echo "----------------------"
    
    total=$(wc -l < "$TEST_LOG_DIR/step_verifier/inference_result_stepverified.jsonl")
    valid=$(grep -c '"is_valid": true' "$TEST_LOG_DIR/step_verifier/inference_result_stepverified.jsonl" || true)
    
    echo "Total trajectories: $total"
    echo "Valid trajectories: $valid"
    echo "Invalid trajectories: $((total - valid))"
    echo ""
    
    echo "First result:"
    head -n 1 "$TEST_LOG_DIR/step_verifier/inference_result_stepverified.jsonl" | python3 -m json.tool
else
    echo "Step verifier output not found at expected location"
fi

echo ""
echo "Full results in: $TEST_LOG_DIR"
echo ""
