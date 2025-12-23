#!/bin/bash
# Run Tree of Thought Search on Maze Navigation Dataset
# This script runs the proper ToT implementation with BFS search

set -e

echo "======================================================================"
echo "Tree of Thought Search - Maze Navigation"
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
    echo "Or run with: NVIDIA_API_KEY='your_key' ./run_maze_tot_search.sh"
    exit 1
fi

# Create temporary keys.json file
mkdir -p keys
cat > keys/keys.json << EOF
{
  "NVIDIA_API_KEY": "$NVIDIA_API_KEY"
}
EOF

# Configuration
MODEL_NAME="qwen/qwen2.5-4b-instruct"
API_BASE="https://integrate.api.nvidia.com/v1"
BASE_LOG_DIR="./logs/MAZE_TOT_SEARCH"
NUM_SAMPLES=${NUM_SAMPLES:-10}  # Default to 10 samples for faster testing

echo "Configuration:"
echo "  Model: $MODEL_NAME (4B - faster than 7B)"
echo "  API Base: $API_BASE"
echo "  Samples: $NUM_SAMPLES (much smaller for performance testing)"
echo "  Log Directory: $BASE_LOG_DIR"
echo ""

# Tree of Thought Search Parameters - Optimized for Performance
BRANCHING_FACTOR=${TOT_BRANCHING_FACTOR:-2}
MAX_DEPTH=${TOT_MAX_DEPTH:-6}
SEARCH_METHOD=${TOT_SEARCH_METHOD:-"bfs"}

echo "ToT Search Parameters (Optimized):"
echo "  Branching Factor: $BRANCHING_FACTOR (reduced from 3)"
echo "  Max Depth: $MAX_DEPTH (reduced from 10)"
echo "  Search Method: $SEARCH_METHOD"
echo "  Early Termination: Enabled"
echo "  Evaluation Caching: Enabled"
echo ""

echo "======================================================================"
echo "Running Tree of Thought Search"
echo "======================================================================"

python main.py \
    --exp_config MAZE_TOT_SEARCH_PIPELINE \
    --model_config NVIDIA_QWEN2_5_4B_INSTRUCT_CONFIG \    --model_name Qwen/Qwen2.5-4B-Instruct \    --exp_logdir $BASE_LOG_DIR \
    --tot_branching_factor $BRANCHING_FACTOR \
    --tot_max_depth $MAX_DEPTH \
    --tot_search_method $SEARCH_METHOD \
    --max_concurrent 1 \
    --limit $NUM_SAMPLES

echo ""
echo "✓ Tree of Thought Search complete"
echo ""

# Display results
echo "======================================================================"
echo "RESULTS SUMMARY"
echo "======================================================================"

# Python script to parse and display results
cat > /tmp/tot_results_parser.py << 'PYEOF'
import json
import os
from pathlib import Path

base_dir = Path("./logs/MAZE_TOT_SEARCH")

print("\nTree of Thought Search Results:")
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
            
            for line in lines:
                data = json.loads(line)
                if data.get("tot_search_successful"):
                    successful_searches += 1
                total_depth += data.get("tot_search_depth", 0)
                total_value += data.get("tot_best_value", 0.0)
            
            print(f"Total samples processed: {total}")
            print(f"Successful searches: {successful_searches} ({successful_searches/total*100:.1f}%)")
            print(f"Failed searches: {total-successful_searches} ({(total-successful_searches)/total*100:.1f}%)")
            print(f"Average search depth: {total_depth/total:.1f}")
            print(f"Average best value: {total_value/total:.3f}")
            
    except Exception as e:
        print(f"Error parsing ToT results: {e}")
else:
    print("ToT search results not found!")

# Look for final accuracy results
eval_files = list(base_dir.glob("**/ToTSearch_Accuracy.json"))
if eval_files:
    try:
        with open(eval_files[0]) as f:
            data = json.load(f)
            accuracy = data.get("SubstringExistsMatch_result", "N/A")
            if isinstance(accuracy, (int, float)):
                print(f"\nFinal Accuracy: {accuracy:.2%}")
            else:
                print(f"\nFinal Accuracy: {accuracy}")
    except Exception as e:
        print(f"Error parsing accuracy: {e}")

print(f"\nDetailed results saved in: {base_dir}")
print("="*50)
PYEOF

python /tmp/tot_results_parser.py

# Cleanup
rm -f /tmp/tot_results_parser.py
rm -f keys/keys.json

echo ""
echo "To view detailed logs:"
echo "  ls -la $BASE_LOG_DIR"
echo ""
echo "To run with different parameters:"
echo "  NUM_SAMPLES=5 ./run_maze_tot_search.sh                    # Even smaller test"
echo "  NUM_SAMPLES=20 TOT_BRANCHING_FACTOR=1 ./run_maze_tot_search.sh  # Larger test"
echo ""