#!/bin/bash
# Fast Tree of Thought Search on Maze Navigation Dataset
# This script runs an optimized ToT implementation with reduced parameters for faster execution

set -e

echo "======================================================================"
echo "Fast Tree of Thought Search - Maze Navigation"
echo "======================================================================"
echo ""

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to single GPU
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

# Set HuggingFace cache to /home1 partition (more disk space)
export HF_HOME="/home1/models/huggingface_cache"
export HUGGINGFACE_HUB_CACHE="/home1/models/huggingface_cache"
sudo mkdir -p "$HF_HOME"
echo "Using HuggingFace cache directory: $HF_HOME"

# Check if VLLM is available
if ! command -v vllm &> /dev/null; then
    echo "VLLM not found. Installing VLLM..."
    pip install vllm
fi

# VLLM server configuration
VLLM_PORT=${VLLM_PORT:-8000}
MODEL_PATH="Qwen/Qwen3-4B"
echo "Starting local VLLM server..."
echo "Port: $VLLM_PORT"
echo "Model: $MODEL_PATH"

# Start VLLM server in background
nohup vllm serve $MODEL_PATH \
    --port $VLLM_PORT \
    --host 0.0.0.0 \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.3 \
    --enforce-eager \
    > vllm_server.log 2>&1 &

VLLM_PID=$!
echo "VLLM server started with PID: $VLLM_PID"

# Wait for server to be ready
echo "Waiting for VLLM server to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:$VLLM_PORT/health > /dev/null; then
        echo "VLLM server is ready!"
        break
    fi
    sleep 2
    if [ $i -eq 30 ]; then
        echo "VLLM server failed to start. Check vllm_server.log"
        exit 1
    fi
done

# Configuration
MODEL_NAME="qwen/qwen4b"
API_BASE="https://integrate.api.nvidia.com/v1"
BASE_LOG_DIR="./logs/MAZE_TOT_FAST"
NUM_SAMPLES=${NUM_SAMPLES:-50}  # Default to 20 samples for fast testing

echo "Configuration:"
echo "  Model: $MODEL_NAME"
echo "  API Base: $API_BASE"
echo "  Samples: $NUM_SAMPLES"
echo "  Log Directory: $BASE_LOG_DIR"
echo ""

# Fast Tree of Thought Search Parameters
BRANCHING_FACTOR=${TOT_BRANCHING_FACTOR:-2}
MAX_DEPTH=${TOT_MAX_DEPTH:-4}
SEARCH_METHOD=${TOT_SEARCH_METHOD:-"bfs"}

echo "Fast ToT Search Parameters:"
echo "  Branching Factor: $BRANCHING_FACTOR (minimal for speed)"
echo "  Max Depth: $MAX_DEPTH (shallow for speed)"
echo "  Search Method: $SEARCH_METHOD"
echo "  Early Termination: Enabled"
echo "  Evaluation Caching: Enabled"
echo "  Max Candidates per Level: 2"
echo ""

echo "======================================================================"
echo "Running Fast Tree of Thought Search"
echo "======================================================================"

python main.py \
    --exp_config MAZE_TOT_SEARCH_PIPELINE \
    --local_vllm \
    --model_name Qwen/Qwen3-4B \
    --ports 8000 \
    --num_servers 1 \
    --exp_logdir $BASE_LOG_DIR \
    --tot_branching_factor $BRANCHING_FACTOR \
    --tot_max_depth $MAX_DEPTH \
    --tot_search_method $SEARCH_METHOD \
    --tot_early_termination True \
    --tot_cache_evaluations True \
    --tot_max_candidates_per_level 2 \
    --max_concurrent 1 \
    --limit $NUM_SAMPLES

echo ""
echo "✓ Fast Tree of Thought Search complete"
echo ""

# Cleanup: Stop VLLM server
if [ ! -z "$VLLM_PID" ]; then
    echo "Stopping VLLM server (PID: $VLLM_PID)..."
    kill $VLLM_PID 2>/dev/null || true
    sleep 2
    # Force kill if still running
    kill -9 $VLLM_PID 2>/dev/null || true
fi

# Display results
echo "======================================================================"
echo "RESULTS SUMMARY"
echo "======================================================================"

# Python script to parse and display results
cat > /tmp/tot_fast_results_parser.py << 'PYEOF'
import json
import os
from pathlib import Path

base_dir = Path("./logs/MAZE_TOT_FAST")

print("\nFast Tree of Thought Search Results:")
print("-" * 50)

# Look for ToT search results
tot_file = base_dir / "tot_search_output" / "tot_search_results.jsonl"
if tot_file.exists():
    try:
        with open(tot_file) as f:
            lines = f.readlines()
            total = len(lines)
            
            successful_searches = 0
            total_depth = 0
            total_value = 0.0
            early_terminations = 0
            
            for line in lines:
                data = json.loads(line)
                if data.get("tot_search_successful"):
                    successful_searches += 1
                total_depth += data.get("tot_search_depth", 0)
                total_value += data.get("tot_best_value", 0.0)
                
                # Check if early termination was used
                if data.get("tot_search_depth", 0) < 4:  # Less than max depth
                    early_terminations += 1
            
            print(f"Total samples processed: {total}")
            print(f"Successful searches: {successful_searches} ({successful_searches/total*100:.1f}%)")
            print(f"Failed searches: {total-successful_searches} ({(total-successful_searches)/total*100:.1f}%)")
            print(f"Average search depth: {total_depth/total:.1f}")
            print(f"Average best value: {total_value/total:.3f}")
            print(f"Early terminations: {early_terminations} ({early_terminations/total*100:.1f}%)")
            
    except Exception as e:
        print(f"Error parsing ToT results: {e}")
else:
    print("No ToT search results found. Check if the pipeline completed successfully.")

print("\n" + "=" * 50)
PYEOF

python /tmp/tot_fast_results_parser.py

# Cleanup
rm -f keys/keys.json
rm -f /tmp/tot_fast_results_parser.py

echo ""
echo "Fast ToT search completed!"
echo ""
echo "Performance Notes:"
echo "- Reduced branching factor and max depth for 4-8x speed improvement"
echo "- Early termination stops search when high-confidence solution found"
echo "- Caching prevents redundant API calls for repeated states"
echo "- Improved pruning reduces search space exploration"
echo ""
echo "To run with different parameters:"
echo "  TOT_BRANCHING_FACTOR=1 TOT_MAX_DEPTH=3 NUM_SAMPLES=50 ./run_maze_tot_fast.sh"
echo ""