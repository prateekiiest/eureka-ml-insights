#!/bin/bash
# Quick test script to run all variants on a small dataset sample
# This allows rapid testing and accuracy comparison on just 10 samples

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

BASE_LOG_DIR="./logs/maze_quicktest_$(date +%Y%m%d_%H%M%S)"
SAMPLE_SIZE=10  # Small sample for quick testing

echo "======================================================================"
echo "Maze Quick Test - All Variants Comparison"
echo "======================================================================"
echo "Sample size: $SAMPLE_SIZE"
echo "Base log directory: $BASE_LOG_DIR"
echo ""
echo "This will test:"
echo "  1. Best-of-K (K=2)"
echo "  2. Best-of-K (K=4)"
echo "  3. Best-of-K (K=8)"
echo "  4. Tree of Thought (K=2)"
echo "  5. Step Verifier Binary"
echo "  6. Step Verifier Detailed"
echo ""

# Create a Python script to add SamplerTransform to the pipeline
cat > /tmp/quicktest_config.py << 'PYEOF'
import os
import sys
sys.path.insert(0, '/home/ganesh/eureka-ml-insights')

from eureka_ml_insights.user_configs.vision_language.maze_bestofk_experiment import (
    MAZE_BESTOFK_ORACLE_PIPELINE,
    MAZE_BESTOFK_ORACLE_TOT_PIPELINE,
)
from eureka_ml_insights.data_utils import SamplerTransform, SequenceTransform, MultiplyTransform
from eureka_ml_insights.configs import ModelConfig, PipelineConfig

class MAZE_QUICKTEST_BASIC_PIPELINE(MAZE_BESTOFK_ORACLE_PIPELINE):
    """Quick test with limited samples."""
    def configure_pipeline(self, model_config: ModelConfig, resume_from: str = None, **kwargs) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        k = int(kwargs.get("k", 2))
        # Replace transform with sampler followed by multiply
        self.data_processing_comp.data_reader_config.init_args["transform"] = SequenceTransform([
            SamplerTransform(sample_count=10, random_seed=42),
            MultiplyTransform(n_repeats=k),
        ])
        return config

class MAZE_QUICKTEST_TOT_PIPELINE(MAZE_BESTOFK_ORACLE_TOT_PIPELINE):
    """Quick test with ToT and limited samples."""
    def configure_pipeline(self, model_config: ModelConfig, resume_from: str = None, **kwargs) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        k = int(kwargs.get("k", 2))
        # Replace transform with sampler followed by multiply
        self.data_processing_comp.data_reader_config.init_args["transform"] = SequenceTransform([
            SamplerTransform(sample_count=10, random_seed=42),
            MultiplyTransform(n_repeats=k),
        ])
        return config
PYEOF

# Variant 1: Best-of-K (K=2)
echo "======================================================================"
echo "Variant 1: Best-of-K (K=2) - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_BASIC_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG
import os

pipeline = MAZE_QUICKTEST_BASIC_PIPELINE()
config = pipeline.configure_pipeline(
    NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG,
    k=2,
    max_concurrent=5,
    exp_logdir='${BASE_LOG_DIR}/bestof_k2'
)
pipeline.run(NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG, exp_logdir='${BASE_LOG_DIR}/bestof_k2', k=2, max_concurrent=5)
"

echo ""
echo "✓ Variant 1 complete"
echo ""

# Variant 2: Best-of-K (K=4)
echo "======================================================================"
echo "Variant 2: Best-of-K (K=4) - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_BASIC_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG

pipeline = MAZE_QUICKTEST_BASIC_PIPELINE()
pipeline.run(NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG, exp_logdir='${BASE_LOG_DIR}/bestof_k4', k=4, max_concurrent=5)
"

echo ""
echo "✓ Variant 2 complete"
echo ""

# Variant 3: Best-of-K (K=8)
echo "======================================================================"
echo "Variant 3: Best-of-K (K=8) - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_BASIC_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG

pipeline = MAZE_QUICKTEST_BASIC_PIPELINE()
pipeline.run(NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG, exp_logdir='${BASE_LOG_DIR}/bestof_k8', k=8, max_concurrent=5)
"

echo ""
echo "✓ Variant 3 complete"
echo ""

# Variant 4: Tree of Thought (K=2)
echo "======================================================================"
echo "Variant 4: Tree of Thought (K=2) - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_TOT_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG

pipeline = MAZE_QUICKTEST_TOT_PIPELINE()
pipeline.run(NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG, exp_logdir='${BASE_LOG_DIR}/tot_k2', k=2, max_concurrent=5)
"

echo ""
echo "✓ Variant 4 complete"
echo ""

# Variant 5: Step Verifier Binary
echo "======================================================================"
echo "Variant 5: Step Verifier Binary - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_BASIC_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG

pipeline = MAZE_QUICKTEST_BASIC_PIPELINE()
pipeline.run(
    NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG,
    exp_logdir='${BASE_LOG_DIR}/step_verifier_binary',
    k=1,
    enable_step_verifier=True,
    step_mode='binary',
    step_max_steps=50,
    step_retries=3,
    max_concurrent=1
)
"

echo ""
echo "✓ Variant 5 complete"
echo ""

# Variant 6: Step Verifier Detailed
echo "======================================================================"
echo "Variant 6: Step Verifier Detailed - Testing on $SAMPLE_SIZE samples"
echo "======================================================================"
python -c "
import sys
sys.path.insert(0, '/tmp')
from quicktest_config import MAZE_QUICKTEST_BASIC_PIPELINE
from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG

pipeline = MAZE_QUICKTEST_BASIC_PIPELINE()
pipeline.run(
    NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG,
    exp_logdir='${BASE_LOG_DIR}/step_verifier_detailed',
    k=1,
    enable_step_verifier=True,
    step_mode='detailed',
    step_max_steps=50,
    step_retries=3,
    max_concurrent=1
)
"

echo ""
echo "✓ Variant 6 complete"
echo ""

# Generate comprehensive summary
echo "======================================================================"
echo "Generating Results Summary"
echo "======================================================================"

python3 << 'EOF'
import json
import os
from pathlib import Path
from collections import defaultdict

base_dir = Path(os.environ["BASE_LOG_DIR"])

print("\n" + "="*80)
print(f"MAZE QUICK TEST RESULTS - {os.environ['SAMPLE_SIZE']} SAMPLES PER VARIANT")
print("="*80 + "\n")

variants = {
    "Best-of-K (K=2)": base_dir / "bestof_k2",
    "Best-of-K (K=4)": base_dir / "bestof_k4",
    "Best-of-K (K=8)": base_dir / "bestof_k8",
    "ToT (K=2)": base_dir / "tot_k2",
    "Step Verifier Binary": base_dir / "step_verifier_binary",
    "Step Verifier Detailed": base_dir / "step_verifier_detailed",
}

results = {}

for name, log_dir in variants.items():
    print(f"\n{name}:")
    print("-" * 80)
    
    # Try to find Oracle results (ground truth evaluation)
    oracle_files = list(log_dir.glob("**/Oracle_*.json"))
    if oracle_files:
        for f in sorted(oracle_files):
            try:
                with open(f) as fp:
                    data = json.load(fp)
                    if isinstance(data, dict):
                        print(f"\n  📊 {f.stem}:")
                        # Store metrics for comparison
                        if name not in results:
                            results[name] = {}
                        for key, val in data.items():
                            if isinstance(val, (int, float)):
                                print(f"    {key}: {val:.4f}" if isinstance(val, float) else f"    {key}: {val}")
                                results[name][key] = val
                            else:
                                print(f"    {key}: {val}")
            except Exception as e:
                print(f"  ⚠️  Could not parse {f.name}: {e}")
    
    # Check for BestOfK results
    bestofk_files = list(log_dir.glob("**/BestOf*.json"))
    if bestofk_files:
        print(f"\n  📈 Best-of-K aggregation files found: {len(bestofk_files)}")
        for f in sorted(bestofk_files)[:2]:  # Show first 2
            try:
                with open(f) as fp:
                    data = json.load(fp)
                    if isinstance(data, dict):
                        print(f"    {f.stem}:")
                        for key, val in list(data.items())[:3]:
                            if isinstance(val, (int, float)):
                                print(f"      {key}: {val:.4f}" if isinstance(val, float) else f"      {key}: {val}")
            except:
                pass
    
    # Check step verifier output if applicable
    step_verifier_file = log_dir / "step_verifier" / "inference_result_stepverified.jsonl"
    if step_verifier_file.exists():
        try:
            with open(step_verifier_file) as fp:
                lines = fp.readlines()
                total = len(lines)
                valid = sum(1 for line in lines if '"is_valid": true' in line or '"is_valid":true' in line)
                print(f"\n  🔍 Step Verifier Results:")
                print(f"    Total trajectories: {total}")
                print(f"    Valid trajectories: {valid} ({valid/total*100:.1f}%)")
                print(f"    Invalid trajectories: {total-valid} ({(total-valid)/total*100:.1f}%)")
        except Exception as e:
            print(f"  ⚠️  Step verifier file found but could not parse: {e}")
    
    print()

# Comparison table
print("\n" + "="*80)
print("COMPARATIVE SUMMARY")
print("="*80)

# Find common metrics
all_metrics = set()
for variant_results in results.values():
    all_metrics.update(variant_results.keys())

numeric_metrics = [m for m in all_metrics if any(isinstance(results[v].get(m), (int, float)) for v in results)]

if numeric_metrics:
    print("\nKey Metrics Comparison:")
    print("-" * 80)
    
    # Print header
    print(f"{'Metric':<30}", end="")
    for variant in variants.keys():
        print(f"{variant:<20}", end="")
    print()
    print("-" * 80)
    
    # Print each metric
    for metric in sorted(numeric_metrics):
        print(f"{metric:<30}", end="")
        for variant in variants.keys():
            val = results.get(variant, {}).get(metric, "N/A")
            if isinstance(val, float):
                print(f"{val:<20.4f}", end="")
            elif isinstance(val, int):
                print(f"{val:<20}", end="")
            else:
                print(f"{val:<20}", end="")
        print()

print("\n" + "="*80)
print(f"\n✅ All tests complete! Results saved in: {base_dir}")
print("\nQuick insights:")
print("  - Compare accuracy across different K values")
print("  - See if ToT improves over basic prompting")
print("  - Evaluate step verifier effectiveness")
print("="*80 + "\n")
EOF

echo ""
echo "======================================================================"
echo "Quick test complete!"
echo "======================================================================"
echo "Results directory: ${BASE_LOG_DIR}"
echo ""

# Cleanup temporary files
rm -f /tmp/quicktest_config.py
rm -f keys/keys.json
echo "Cleaned up temporary files"
