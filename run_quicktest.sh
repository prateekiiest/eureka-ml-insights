#!/bin/bash
# Quick accuracy test - runs all 6 variants across full dataset
# Pass a number as first argument to limit samples for quick testing

set -e

# Configuration
API_KEY="${NVIDIA_API_KEY}"
NUM_SAMPLES="${1:-50}"  # No default limit - runs all samples unless specified
SAMPLE_SEED="${SAMPLE_SEED:-42}"

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to GPU 0
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

echo "Using sampler seed: $SAMPLE_SEED"

# Hugging Face token for private model access (can be overridden in environment)
export HF_TOKEN="${HF_TOKEN:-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}"
echo "Using HF_TOKEN: ${HF_TOKEN:0:8}..."

if [ -z "$API_KEY" ]; then
    echo "ERROR: NVIDIA_API_KEY not set"
    echo "Usage: export NVIDIA_API_KEY='your_key' && ./run_quicktest.sh [num_samples]"
    exit 1
fi

# Create temporary keys.json
mkdir -p keys
cat > keys/keys.json << EOF
{
  "your_nvidia_api_key_name": "$API_KEY"
}
EOF

BASE_LOG_DIR="./logs_Qwen4B/quicktest_$(date +%Y%m%d_%H%M%S)"
export BASE_LOG_DIR

if [ -z "$NUM_SAMPLES" ]; then
    echo "=========================================="
    echo "Quick Accuracy Test (ALL samples)"
    echo "=========================================="
else
    echo "=========================================="
    echo "Quick Accuracy Test ($NUM_SAMPLES samples)"
    echo "=========================================="
fi
echo ""

# Function to add sampler to config
add_sampler() {
    cat << 'PYCODE'
import sys
import os
sys.path.insert(0, os.getcwd())
NUM_SAMPLES_STR = os.environ.get("NUM_SAMPLES", "")
NUM_SAMPLES = int(NUM_SAMPLES_STR) if NUM_SAMPLES_STR else None
SAMPLE_SEED_STR = os.environ.get("SAMPLE_SEED", "")
SAMPLE_SEED = int(SAMPLE_SEED_STR) if SAMPLE_SEED_STR else 42

# Monkey-patch to add sampler per-class correctly (only if NUM_SAMPLES is specified)
def make_patched_configure(original_configure):
    def patched_configure(self, model_config, resume_from=None, **kwargs):
        from eureka_ml_insights.data_utils import SamplerTransform, SequenceTransform, MultiplyTransform
        config = original_configure(self, model_config, resume_from, **kwargs)

        # Only apply sampler if NUM_SAMPLES is specified
        if NUM_SAMPLES is None:
            return config

        # Get existing transform
        existing_transform = self.data_processing_comp.data_reader_config.init_args.get("transform")
        k = int(kwargs.get("k", 2))

        # Create new transform with sampler
        if existing_transform and hasattr(existing_transform, "n_repeats"):
            # Already has MultiplyTransform
            self.data_processing_comp.data_reader_config.init_args["transform"] = SequenceTransform([
                SamplerTransform(sample_count=NUM_SAMPLES, random_seed=SAMPLE_SEED),
                MultiplyTransform(n_repeats=k),
            ])
        elif existing_transform:
            # Has other transform, wrap it
            self.data_processing_comp.data_reader_config.init_args["transform"] = SequenceTransform([
                SamplerTransform(sample_count=NUM_SAMPLES, random_seed=SAMPLE_SEED),
                existing_transform,
            ])
        else:
            # No transform, just add sampler
            self.data_processing_comp.data_reader_config.init_args["transform"] = SamplerTransform(
                sample_count=NUM_SAMPLES, random_seed=SAMPLE_SEED
            )

        return config
    return patched_configure

# Apply patch
from eureka_ml_insights.user_configs.vision_language.maze_bestofk_experiment import (
    MAZE_BESTOFK_ORACLE_PIPELINE,
    MAZE_BESTOFK_ORACLE_TOT_PIPELINE,
)

MAZE_BESTOFK_ORACLE_PIPELINE.configure_pipeline = make_patched_configure(MAZE_BESTOFK_ORACLE_PIPELINE.configure_pipeline)
MAZE_BESTOFK_ORACLE_TOT_PIPELINE.configure_pipeline = make_patched_configure(MAZE_BESTOFK_ORACLE_TOT_PIPELINE.configure_pipeline)
PYCODE
}

# Export the helper function as Python code
export PATCH_CODE=$(add_sampler)
export NUM_SAMPLES

run_variant() {
    local variant_name="$1"
    local exp_config="$2"
    local log_subdir="$3"
    shift 3
    local extra_args="$@"
    
    echo "----------------------------------------"
    echo "$variant_name"
    echo "----------------------------------------"
    
    python << PYEOF
$PATCH_CODE

import sys, runpy

sys.argv = [
    "main.py",
    "--exp_config", "$exp_config",
    "--model_config", "QWEN4B_LOCAL_CONFIG",
    "--exp_logdir", "${BASE_LOG_DIR}/$log_subdir",
    $extra_args
]

runpy.run_path('main.py', run_name='__main__')
PYEOF
    
    echo "✓ $variant_name complete"
    echo ""
}

run_variant "1. Best-of-K (K=1)" "MAZE_BESTOFK_ORACLE_PIPELINE" "bestof_k2" '"--k", "1", "--max_concurrent", "5"'


# Run all variants
run_variant "1. Best-of-K (K=2)" "MAZE_BESTOFK_ORACLE_PIPELINE" "bestof_k2" '"--k", "2", "--max_concurrent", "5"'
run_variant "2. Best-of-K (K=4)" "MAZE_BESTOFK_ORACLE_PIPELINE" "bestof_k4" '"--k", "4", "--max_concurrent", "5"'
#run_variant "3. Best-of-K (K=8)" "MAZE_BESTOFK_ORACLE_PIPELINE" "bestof_k8" '"--k", "8", "--max_concurrent", "5"'
#run_variant "4. ToT (K=2)" "MAZE_BESTOFK_ORACLE_TOT_PIPELINE" "tot_k2" '"--k", "2", "--max_concurrent", "5"'

# Additional ToT variants for K=4 and K=8
#run_variant "4b. ToT (K=4)" "MAZE_BESTOFK_ORACLE_TOT_PIPELINE" "tot_k4" '"--k", "4", "--max_concurrent", "5"'
#run_variant "4c. ToT (K=8)" "MAZE_BESTOFK_ORACLE_TOT_PIPELINE" "tot_k8" '"--k", "8", "--max_concurrent", "5"'

run_variant "5. Step Verifier Binary" "MAZE_BESTOFK_ORACLE_PIPELINE" "step_verifier_binary" '"--k", "1", "--enable_step_verifier", "True", "--step_mode", "binary", "--step_max_steps", "50", "--step_retries", "3", "--eval_model_config", "NVIDIA_QWQ32B_CONFIG"'
#run_variant "6. Step Verifier Detailed" "MAZE_BESTOFK_ORACLE_PIPELINE" "step_verifier_detailed" '"--k", "1", "--enable_step_verifier", "True", "--step_mode", "detailed", "--step_max_steps", "50", "--step_retries", "3", "--eval_model_config", "NVIDIA_QWQ32B_CONFIG"'

echo "=========================================="
echo "All variants complete!"
echo "Results in: $BASE_LOG_DIR"
echo "=========================================="

# Show quick summary
python3 << 'EOF'
import os
import json
from pathlib import Path

base_dir = Path(os.environ["BASE_LOG_DIR"])
num_samples_str = os.environ.get('NUM_SAMPLES', '')
if num_samples_str:
    print(f"\nQuick Summary ({num_samples_str} samples each):")
else:
    print(f"\nQuick Summary (ALL samples):")
print("=" * 60)

variants = [
    ("Best-of-K (K=2)", "bestof_k2"),
    ("Best-of-K (K=4)", "bestof_k4"),
    ("Best-of-K (K=8)", "bestof_k8"),
    ("ToT (K=2)", "tot_k2"),
    ("ToT (K=4)", "tot_k4"),
    ("ToT (K=8)", "tot_k8"),
    ("Step Verifier Binary", "step_verifier_binary"),
    ("Step Verifier Detailed", "step_verifier_detailed"),
]

for name, subdir in variants:
    oracle_files = list((base_dir / subdir).glob("**/Oracle_*.json"))
    if oracle_files:
        with open(oracle_files[0]) as f:
            data = json.load(f)
            acc = data.get("SubstringExistsMatch_result", "N/A")
            print(f"{name:<30} Accuracy: {acc}")

print("=" * 60)
EOF

# Cleanup
rm -f keys/keys.json
