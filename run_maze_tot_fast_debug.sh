#!/bin/bash
# Fast Tree of Thought Search on Maze Navigation Dataset
# This script runs an optimized ToT implementation with reduced parameters for faster execution

set -e

echo "======================================================================"
echo "DEBUG: Tree of Thought Search - Single Sample Analysis"
echo "======================================================================"
echo ""
echo "🔍 DEBUG MODE: Running with detailed logging for 1 sample on GPU 1"
echo "📊 Will capture: prompts, values, search paths, and decision trees"
echo ""

# GPU selection: Use GPU 1 for debugging to avoid conflicts
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
else
    export CUDA_VISIBLE_DEVICES="0,1,2"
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

# VLLM server configuration for debugging
VLLM_PORT=${VLLM_PORT:-8001}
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
    > vllm_server_debug.log 2>&1 &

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

# Debug Configuration
MODEL_NAME="qwen/qwen4b"
API_BASE="https://integrate.api.nvidia.com/v1"
BASE_LOG_DIR="./logs/MAZE_TOT_DEBUG"
NUM_SAMPLES=50  # Single sample for detailed analysis
DEBUG_LOG_FILE="debug_tot_analysis.log"

echo "🔧 DEBUG Configuration:"
echo "  Model: $MODEL_NAME"
echo "  API Base: $API_BASE"
echo "  Samples: $NUM_SAMPLES (SINGLE SAMPLE DEBUG)"
echo "  Log Directory: $BASE_LOG_DIR"
echo "  Debug Log: $DEBUG_LOG_FILE"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "  Port: $VLLM_PORT"
echo ""

# Fast Tree of Thought Search Parameters
BRANCHING_FACTOR=${TOT_BRANCHING_FACTOR:-3}
MAX_DEPTH=${TOT_MAX_DEPTH:-4}
SEARCH_METHOD=${TOT_SEARCH_METHOD:-"beam"}

echo "🌲 DEBUG ToT Search Parameters:"
echo "  Branching Factor: $BRANCHING_FACTOR (thoughts per step)"
echo "  Max Depth: $MAX_DEPTH (maximum search levels)"
echo "  Search Method: $SEARCH_METHOD (exploration strategy)"
echo "  Early Termination: Enabled (stop when confident)"
echo "  Evaluation Caching: Enabled (avoid redundant evals)"
echo "  Max Candidates per Level: 2 (pruning threshold)"
echo ""

echo "======================================================================"
echo "🚀 Running DEBUG Tree of Thought Search - Single Sample Analysis"
echo "======================================================================"

# Enable Python debugging and detailed logging
export PYTHONUNBUFFERED=1
export TOT_DEBUG=1

# Start timestamp for analysis
ANALYSIS_START=$(date '+%Y-%m-%d %H:%M:%S')
echo "📊 Analysis started at: $ANALYSIS_START" | tee $DEBUG_LOG_FILE

# Run with detailed logging and capture all output
python main.py \
    --exp_config MAZE_TOT_SEARCH_PIPELINE \
    --local_vllm \
    --model_name Qwen/Qwen3-4B \
    --ports 8001 \
    --num_servers 1 \
    --exp_logdir $BASE_LOG_DIR \
    --tot_branching_factor $BRANCHING_FACTOR \
    --tot_max_depth $MAX_DEPTH \
    --tot_search_method $SEARCH_METHOD \
    --tot_early_termination True \
    --tot_cache_evaluations True \
    --tot_max_candidates_per_level 2 \
    --max_concurrent 1 \
    --limit $NUM_SAMPLES \
    2>&1 | tee -a $DEBUG_LOG_FILE

ANALYSIS_END=$(date '+%Y-%m-%d %H:%M:%S')
echo "" | tee -a $DEBUG_LOG_FILE
echo "📊 Analysis completed at: $ANALYSIS_END" | tee -a $DEBUG_LOG_FILE

echo ""
echo "✅ DEBUG Tree of Thought Search complete!"
echo ""

# Cleanup: Stop VLLM server
if [ ! -z "$VLLM_PID" ]; then
    echo "🛑 Stopping VLLM server (PID: $VLLM_PID)..."
    kill $VLLM_PID 2>/dev/null || true
    sleep 2
    # Force kill if still running
    kill -9 $VLLM_PID 2>/dev/null || true
fi

# Display results
echo "======================================================================"
echo "🔍 DETAILED DEBUG ANALYSIS RESULTS"
echo "======================================================================"

# Enhanced debug analysis script
cat > /tmp/tot_debug_analyzer.py << 'PYEOF'
import json
import os
from pathlib import Path
import re

print("\n🔍 DETAILED DEBUG ANALYSIS - Single Sample ToT Search")
print("=" * 70)

# Check for debug logs
debug_log = "debug_tot_analysis.log"
base_dir = Path("./logs/MAZE_TOT_DEBUG")

print(f"\n📂 Looking for results in: {base_dir}")
print(f"📄 Debug log file: {debug_log}")

# Analyze the debug log for key information
if os.path.exists(debug_log):
    print(f"\n📊 PARSING DEBUG LOG:")
    print("-" * 40)
    
    with open(debug_log, 'r') as f:
        content = f.read()
    
    # Extract prompts
    prompt_matches = re.findall(r'prompt.*?Final Answer:', content, re.DOTALL | re.IGNORECASE)
    if prompt_matches:
        print(f"🎯 PROMPTS GENERATED: {len(prompt_matches)}")
        for i, prompt in enumerate(prompt_matches[:3]):  # Show first 3
            clean_prompt = prompt.replace('\n', ' ').strip()[:200]
            print(f"   Prompt {i+1}: {clean_prompt}...")
    
    # Extract HTTP requests (shows model interactions)
    http_matches = re.findall(r'HTTP Request.*?HTTP/1.1 (\d+)', content)
    if http_matches:
        success_requests = len([r for r in http_matches if r == '200'])
        total_requests = len(http_matches)
        print(f"\n🌐 HTTP REQUESTS:")
        print(f"   Total: {total_requests}")
        print(f"   Successful (200): {success_requests}")
        print(f"   Success Rate: {success_requests/total_requests*100:.1f}%")
    
    # Look for ToT search progress
    tot_matches = re.findall(r'(ToT Search:.*?|tot_search\.py.*?|Processing UID.*?)', content)
    if tot_matches:
        print(f"\n🌲 ToT SEARCH ACTIVITY:")
        for match in tot_matches[:5]:  # Show first 5 activities
            print(f"   {match.strip()}")
    
    # Check for errors
    error_matches = re.findall(r'(Error.*?|Exception.*?|Traceback.*?)', content)
    if error_matches:
        print(f"\n❌ ERRORS DETECTED: {len(error_matches)}")
        for error in error_matches[:2]:
            print(f"   {error.strip()}")
    else:
        print(f"\n✅ NO ERRORS DETECTED")

# Look for actual ToT results
tot_file = base_dir / "tot_search_output" / "tot_search_results.jsonl"
if tot_file.exists():
    print(f"\n📈 ToT SEARCH RESULTS:")
    print("-" * 40)
    
    try:
        with open(tot_file) as f:
            lines = f.readlines()
            
        for i, line in enumerate(lines):
            data = json.loads(line)
            print(f"\n🎯 SAMPLE {i+1} DETAILED ANALYSIS:")
            print(f"   UID: {data.get('uid', 'N/A')}")
            print(f"   Search Successful: {data.get('tot_search_successful', False)}")
            print(f"   Search Depth: {data.get('tot_search_depth', 'N/A')}")
            print(f"   Best Value Score: {data.get('tot_best_value', 'N/A')}")
            print(f"   Search Time: {data.get('tot_search_time', 'N/A')}s")
            
            # Show the actual reasoning path if available
            if 'tot_search_path' in data:
                print(f"   🛤️  Search Path: {data['tot_search_path']}")
            
            # Show the final answer
            if 'tot_final_answer' in data:
                print(f"   💡 Final Answer: {data['tot_final_answer']}")
                
            # Show ground truth for comparison
            if 'ground_truth' in data:
                print(f"   ✅ Ground Truth: {data['ground_truth']}")
                
            # Calculate accuracy
            if 'tot_final_answer' in data and 'ground_truth' in data:
                correct = data['tot_final_answer'] == data['ground_truth']
                print(f"   🎯 Accuracy: {'✅ CORRECT' if correct else '❌ INCORRECT'}")
                
    except Exception as e:
        print(f"❌ Error parsing results: {e}")
else:
    print(f"\n⚠️  No ToT results file found at: {tot_file}")

print(f"\n" + "=" * 70)
print(f"🔍 DEBUG ANALYSIS COMPLETE")
print(f"📁 Full logs available in: {debug_log}")
print(f"📊 Results directory: {base_dir}")
print(f"=" * 70)
PYEOF

python /tmp/tot_debug_analyzer.py

# Final debug summary
echo ""
echo "🔍 DEBUG SUMMARY:"
echo "=================="
echo "📄 Complete log file: $DEBUG_LOG_FILE"
echo "📊 GPU Used: $CUDA_VISIBLE_DEVICES" 
echo "🔢 Samples Processed: $NUM_SAMPLES"
echo "🌲 Search Method: $SEARCH_METHOD"
echo "⚡ Branching Factor: $BRANCHING_FACTOR"
echo "📏 Max Depth: $MAX_DEPTH"
echo ""
echo "💡 To view full debug log: cat $DEBUG_LOG_FILE"
echo "📂 Results location: ./logs/MAZE_TOT_DEBUG/"

# Cleanup
rm -f keys/keys.json
rm -f /tmp/tot_debug_analyzer.py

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