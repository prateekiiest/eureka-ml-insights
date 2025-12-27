#!/bin/bash

# Enhanced Tree of Thought Debug Script with ASCII Maze and Decision Tree Analysis
# Run on GPU 1 with detailed logging for 1 sample

set -e

echo "🔍 ENHANCED ToT SEARCH DEBUG - ASCII MAZES & DECISION TREES 🔍"
echo "============================================================"
echo ""

# GPU Configuration - Use GPU 1
export CUDA_VISIBLE_DEVICES="0,1,2"
echo "Using GPU: $CUDA_VISIBLE_DEVICES"

# Set HuggingFace cache
export HF_HOME="/home1/models/huggingface_cache"
export HUGGINGFACE_HUB_CACHE="/home1/models/huggingface_cache"
sudo mkdir -p "$HF_HOME"

# VLLM server configuration for debug
VLLM_PORT=8001
MODEL_PATH="Qwen/Qwen3-4B"

echo "🚀 Starting VLLM server on GPU 1..."

# Kill any existing VLLM processes
sudo pkill -f vllm 2>/dev/null || true
sleep 3

# Start VLLM server in background with enhanced settings
nohup vllm serve $MODEL_PATH \
    --port $VLLM_PORT \
    --host 0.0.0.0 \
    --tensor-parallel-size 1 \
    --max-model-len 4096 \
    --gpu-memory-utilization 0.6 \
    --enforce-eager \
    --enable-prefix-caching \
    --max-num-seqs 2 \
    > vllm_server_debug_enhanced.log 2>&1 &

VLLM_PID=$!
echo "VLLM server started with PID: $VLLM_PID"

# Wait for server to be ready
echo "⏳ Waiting for VLLM server to be ready..."
for i in {1..30}; do
    if curl -s http://localhost:$VLLM_PORT/health > /dev/null; then
        echo "✅ VLLM server is ready!"
        break
    fi
    sleep 2
    if [ $i -eq 30 ]; then
        echo "❌ VLLM server failed to start. Check logs."
        exit 1
    fi
done

# Configuration for enhanced debug run
BASE_LOG_DIR="./logs/MAZE_TOT_DEBUG_ENHANCED"
NUM_SAMPLES=50

echo ""
echo "📋 Enhanced Debug Configuration:"
echo "  Model: Qwen/Qwen3-4B"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "  Port: $VLLM_PORT"
echo "  Samples: $NUM_SAMPLES"
echo "  Log Directory: $BASE_LOG_DIR"
echo "  ASCII Maze Extraction: ENABLED"
echo "  Decision Tree Logging: ENABLED"
echo ""

echo "🔍 Running Enhanced ToT Search with ASCII Mazes and Decision Tree Logging..."
echo ""

# Run the enhanced ToT search
python main.py \
    --exp_config MAZE_TOT_SEARCH_PIPELINE \
    --local_vllm \
    --model_name Qwen/Qwen3-4B \
    --ports $VLLM_PORT \
    --num_servers 1 \
    --exp_logdir $BASE_LOG_DIR \
    --tot_branching_factor 3 \
    --tot_max_depth 4 \
    --tot_search_method beam \
    --tot_early_termination True \
    --tot_cache_evaluations True \
    --tot_max_candidates_per_level 2 \
    --max_concurrent 1 \
    --limit $NUM_SAMPLES \
    2>&1 | tee enhanced_debug_analysis.log

echo ""
echo "🔍 ENHANCED ANALYSIS COMPLETE!"
echo ""

# Stop VLLM server
if [ ! -z "$VLLM_PID" ]; then
    echo "🛑 Stopping VLLM server..."
    sudo kill $VLLM_PID 2>/dev/null || true
    sleep 2
    sudo kill -9 $VLLM_PID 2>/dev/null || true
fi

echo ""
echo "📊 DETAILED RESULTS ANALYSIS"
echo "============================="

# Find the latest experiment directory
LATEST_EXP_DIR=$(find $BASE_LOG_DIR -type d -name "2025-*" | sort | tail -1)

if [ -n "$LATEST_EXP_DIR" ] && [ -d "$LATEST_EXP_DIR" ]; then
    echo "📁 Latest experiment: $LATEST_EXP_DIR"
    echo ""
    
    # Check for ToT search results
    TOT_RESULTS="$LATEST_EXP_DIR/tot_search_output/tot_search_results.jsonl"
    if [ -f "$TOT_RESULTS" ]; then
        echo "📋 ToT Search Results:"
        echo "---------------------"
        cat "$TOT_RESULTS" | jq '.' 2>/dev/null || cat "$TOT_RESULTS"
        echo ""
    fi
    
    # Check for decision tree files
    echo "🌳 Decision Tree Analysis:"
    echo "-------------------------"
    DECISION_TREES=$(find "$LATEST_EXP_DIR" -name "decision_tree_*.json" 2>/dev/null)
    
    if [ -n "$DECISION_TREES" ]; then
        for tree_file in $DECISION_TREES; do
            echo "📊 Decision Tree: $(basename $tree_file)"
            echo "File: $tree_file"
            
            # Extract key information
            if command -v jq >/dev/null 2>&1; then
                echo ""
                echo "🔢 Search Statistics:"
                jq '.search_stats' "$tree_file" 2>/dev/null || echo "Could not parse search stats"
                
                echo ""
                echo "🌳 Decision Tree Summary:"
                jq '.decision_tree | length' "$tree_file" 2>/dev/null | xargs echo "Total decision points:"
                
                echo ""
                echo "🎯 First Decision Point (with ASCII maze):"
                jq '.decision_tree[0]' "$tree_file" 2>/dev/null || echo "Could not parse first decision point"
                
                echo ""
                echo "📝 ASCII Maze Extracted:"
                jq -r '.decision_tree[0].ascii_maze // "No ASCII maze found"' "$tree_file" 2>/dev/null
                
            else
                echo "Install jq for detailed JSON analysis: sudo apt-get install jq"
                echo "Raw file content:"
                head -50 "$tree_file"
            fi
            echo ""
            echo "=" * 60
        done
    else
        echo "No decision tree files found"
    fi
    
    # Check processed prompts
    PROCESSED_PROMPTS="$LATEST_EXP_DIR/data_processing_output/processed_prompts.jsonl"
    if [ -f "$PROCESSED_PROMPTS" ]; then
        echo ""
        echo "📝 Original vs Enhanced Prompts:"
        echo "--------------------------------"
        echo "Original prompt (first 500 chars):"
        head -c 500 "$PROCESSED_PROMPTS"
        echo ""
        echo ""
        echo "Check decision tree files for enhanced prompts with ASCII mazes"
    fi
    
else
    echo "❌ No experiment results found in $BASE_LOG_DIR"
fi

echo ""
echo "🎯 KEY FINDINGS SUMMARY:"
echo "========================"
echo ""
echo "1. ASCII Maze Extraction:"
echo "   - Check if 'ascii_maze_included: true' in results"
echo "   - Look for ASCII maze patterns in decision tree files"
echo ""
echo "2. Decision Tree Structure:"
echo "   - Each decision point shows proposals and evaluations"
echo "   - Enhanced prompts include ASCII maze representations"  
echo "   - Search statistics track exploration efficiency"
echo ""
echo "3. Files to examine:"
echo "   - enhanced_debug_analysis.log (this run's output)"
echo "   - $LATEST_EXP_DIR/decision_tree_uid_0.json (full decision tree)"
echo "   - vllm_server_debug_enhanced.log (server logs)"
echo ""

echo "✅ Enhanced debug analysis complete!"