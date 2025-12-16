#!/bin/bash
# Simple quick test - runs all 6 variants on 10 samples
# This is the simplest approach for quick accuracy checking

set -e

API_KEY="${NVIDIA_API_KEY}"
NUM_SAMPLES=50  # Fixed small sample for quick testing

# GPU selection: allow override via GPU_DEVICES, else respect existing CUDA_VISIBLE_DEVICES, else default to GPU 0
if [ -n "${GPU_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="$GPU_DEVICES"
elif [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    export CUDA_VISIBLE_DEVICES="0"
fi
echo "Using GPUs (CUDA_VISIBLE_DEVICES): $CUDA_VISIBLE_DEVICES"

if [ -z "$API_KEY" ]; then
    echo "ERROR: Set NVIDIA_API_KEY first"
    echo "  export NVIDIA_API_KEY='your_key'"
    exit 1
fi

# Create keys file
mkdir -p keys
echo "{\"your_nvidia_api_key_name\": \"$API_KEY\"}" > keys/keys.json

BASE_LOG_DIR="./logs_50_samples/quicktest_$(date +%Y%m%d_%H%M%S)"

echo "=========================================="
echo "Quick Test: All 6 Variants ($NUM_SAMPLES samples each)"
echo "=========================================="
echo "Results will be in: $BASE_LOG_DIR"
echo ""

# Create temporary config file with SamplerTransform
cat > /tmp/maze_quicktest.py << 'EOF'
import os
import sys
sys.path.insert(0, '/home/ganesh/eureka-ml-insights')

from eureka_ml_insights.user_configs.vision_language.maze_bestofk_experiment import (
    MAZE_BESTOFK_ORACLE_PIPELINE,
    MAZE_BESTOFK_ORACLE_TOT_PIPELINE,
)
from eureka_ml_insights.data_utils import SamplerTransform, SequenceTransform, MultiplyTransform
from eureka_ml_insights.configs import ModelConfig, PipelineConfig


class QuickTestMixin:
    """Mixin to limit samples for quick testing."""
    def _apply_sampler(self, k):
        # Replace or wrap existing transform with sampler
        self.data_processing_comp.data_reader_config.init_args["transform"] = SequenceTransform([
            SamplerTransform(sample_count=10, random_seed=42),
            MultiplyTransform(n_repeats=k),
        ])


class QUICKTEST_BASIC(QuickTestMixin, MAZE_BESTOFK_ORACLE_PIPELINE):
    def configure_pipeline(self, model_config: ModelConfig, resume_from: str = None, **kwargs) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        k = int(kwargs.get("k", 2))
        self._apply_sampler(k)
        return config


class QUICKTEST_TOT(QuickTestMixin, MAZE_BESTOFK_ORACLE_TOT_PIPELINE):
    def configure_pipeline(self, model_config: ModelConfig, resume_from: str = None, **kwargs) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        k = int(kwargs.get("k", 2))
        self._apply_sampler(k)
        return config


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", required=True)
    parser.add_argument("--logdir", required=True)
    parser.add_argument("--k", type=int, default=2)
    parser.add_argument("--enable_step_verifier", type=bool, default=False)
    parser.add_argument("--step_mode", default="binary")
    args = parser.parse_args()
    
    from eureka_ml_insights.configs.model_configs import NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG
    
    if args.variant == "tot":
        pipeline = QUICKTEST_TOT()
    else:
        pipeline = QUICKTEST_BASIC()
    
    pipeline.run(
        NVIDIA_QWEN2_5_7B_INSTRUCT_CONFIG,
        exp_logdir=args.logdir,
        k=args.k,
        enable_step_verifier=args.enable_step_verifier,
        step_mode=args.step_mode,
        step_max_steps=50,
        step_retries=3,
        max_concurrent=5 if args.k > 1 else 1,
    )
EOF

# Run each variant
echo "[1/6] Best-of-K (K=2)..."
python /tmp/maze_quicktest.py --variant basic --logdir ${BASE_LOG_DIR}/bestof_k2 --k 2
echo "✓ Complete"
echo ""

echo "[2/6] Best-of-K (K=4)..."
python /tmp/maze_quicktest.py --variant basic --logdir ${BASE_LOG_DIR}/bestof_k4 --k 4
echo "✓ Complete"
echo ""

echo "[3/6] Best-of-K (K=8)..."
python /tmp/maze_quicktest.py --variant basic --logdir ${BASE_LOG_DIR}/bestof_k8 --k 8
echo "✓ Complete"
echo ""

echo "[4/6] Tree of Thought (K=2)..."
python /tmp/maze_quicktest.py --variant tot --logdir ${BASE_LOG_DIR}/tot_k2 --k 2
echo "✓ Complete"
echo ""

echo "[5/6] Step Verifier Binary..."
python /tmp/maze_quicktest.py --variant basic --logdir ${BASE_LOG_DIR}/step_verifier_binary --k 1 --enable_step_verifier True --step_mode binary
echo "✓ Complete"
echo ""

echo "[6/6] Step Verifier Detailed..."
python /tmp/maze_quicktest.py --variant basic --logdir ${BASE_LOG_DIR}/step_verifier_detailed --k 1 --enable_step_verifier True --step_mode detailed
echo "✓ Complete"
echo ""

# Generate summary
echo "=========================================="
echo "RESULTS SUMMARY"
echo "=========================================="

python3 << 'PYEOF'
import os
import json
from pathlib import Path

base_dir = Path(os.environ["BASE_LOG_DIR"])

variants = [
    ("Best-of-K (K=2)", "bestof_k2"),
    ("Best-of-K (K=4)", "bestof_k4"),
    ("Best-of-K (K=8)", "bestof_k8"),
    ("ToT (K=2)", "tot_k2"),
    ("Step Verifier Binary", "step_verifier_binary"),
    ("Step Verifier Detailed", "step_verifier_detailed"),
]

print(f"\nAccuracy on 10 samples:")
print("-" * 60)

for name, subdir in variants:
    log_path = base_dir / subdir
    oracle_files = list(log_path.glob("**/Oracle_*.json"))
    
    if oracle_files:
        try:
            with open(oracle_files[0]) as f:
                data = json.load(f)
                # Look for accuracy metric
                acc = data.get("SubstringExistsMatch_result", data.get("accuracy", "N/A"))
                if isinstance(acc, float):
                    print(f"{name:<30} {acc:.2%}")
                else:
                    print(f"{name:<30} {acc}")
        except Exception as e:
            print(f"{name:<30} Error: {e}")
    else:
        print(f"{name:<30} No results found")

print("-" * 60)
print(f"\nFull results saved in: {base_dir}")
print("\nTo view detailed results:")
print(f"  ls -R {base_dir}")
print("="*60)
PYEOF

# Cleanup
rm -f /tmp/maze_quicktest.py
rm -f keys/keys.json

echo ""
echo "Done! All 6 variants tested on $NUM_SAMPLES samples each."
