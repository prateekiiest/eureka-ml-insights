# Experiment 1: Best-of-K Performance on Maze Dataset

This experiment reproduces best-of-K performance on the Maze dataset using different verifiers and aggregation schemes.

## Overview

The experiment tests two types of answer verifiers:
1. **Oracle Critic**: Uses ground-truth (GT) answers as the verifier (upper bound performance)
2. **LLM Critic**: Uses Qwen3-instruct-7B as the answer verifier without access to GT answers

For each verifier, we test multiple aggregation schemes:
- **Pass@1**: Average accuracy across K independent samples
- **Best-of-K**: Maximum accuracy when selecting the best answer from K samples
- **Majority Voting**: Accuracy when using majority voting across K samples

## Implementation Details

### Pipeline Architecture

#### Oracle Critic Pipeline (`MAZE_BESTOFK_ORACLE_PIPELINE`)

1. **Data Processing**: Load Maze dataset and create K repeats of each question
2. **Inference**: Generate K candidate answers in parallel using Qwen3-7B-Instruct
3. **Evaluation**: Compare each candidate against ground truth (oracle verification)
4. **Aggregation**:
   - Calculate individual Pass@1 scores for each of K runs
   - Select best answer per question (Best-of-K)
   - Apply majority voting across K answers

#### LLM Critic Pipeline (`MAZE_BESTOFK_LLM_CRITIC_PIPELINE`)

1. **Data Processing**: Load Maze dataset and create K repeats of each question
2. **Inference**: Generate K candidate answers in parallel using Qwen3-7B-Instruct
3. **Critic Prompt Processing**: Prepare prompts for LLM critic to verify each answer
4. **Critic Inference**: Use Qwen3-7B-Instruct as critic to verify each candidate
5. **Critic Score Extraction**: Parse critic responses to extract verification scores
6. **Aggregation**:
   - Select answer with highest critic score per question (Best-of-K)
   - Apply majority voting across K answers
7. **Ground Truth Evaluation**: Compare selected answers against GT to measure actual accuracy

### Key Features

- **Parallel Sampling**: K outputs are generated in parallel using `MultiplyTransform(n_repeats=K)`
- **Configurable K**: Can test different values (K=1, 3, 5, 10, etc.)
- **Two Evaluation Modes**: 
  - Oracle: Direct comparison with ground truth
  - LLM Critic: No access to ground truth, relies on model's self-verification
- **Multiple Metrics**: Pass@1, Best-of-K, Majority Vote
- **Task-level Analysis**: Results broken down by maze task type

## Usage

### Quick Start

Run all experiments with default settings:
```bash
./run_maze_bestofk_experiment.sh
```

### Custom Configuration

Run individual experiments:

**Oracle Critic with K=5:**
```bash
python main.py \
    --experiment MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config VLLM_QWEN3_CONFIG \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --log_dir ./results/oracle_k5 \
    --k 5 \
    --max_concurrent 10
```

**LLM Critic with K=5:**
```bash
python main.py \
    --experiment MAZE_BESTOFK_LLM_CRITIC_PIPELINE \
    --model_config VLLM_QWEN3_CONFIG \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --critic_model_config VLLM_QWEN3_CONFIG \
    --log_dir ./results/llm_critic_k5 \
    --k 5 \
    --max_concurrent 10
```

### Parameters

- `--experiment`: Pipeline to run (MAZE_BESTOFK_ORACLE_PIPELINE or MAZE_BESTOFK_LLM_CRITIC_PIPELINE)
- `--model_config`: Model configuration (e.g., VLLM_QWEN3_CONFIG)
- `--model_name`: Model name/path (e.g., Qwen/Qwen2.5-7B-Instruct)
- `--critic_model_config`: (LLM Critic only) Model config for the critic
- `--log_dir`: Directory to save results
- `--k`: Number of samples to generate per question
- `--max_concurrent`: Maximum concurrent inference requests

## Expected Results

### Results Structure

Results are saved in the following structure:
```
experiment_results/maze_bestofk/
├── oracle_k1/
│   ├── oracle_eval_report/
│   │   ├── Oracle_AveragePass1.json
│   │   └── ...
│   ├── bestof1_eval_report/
│   │   └── Oracle_BestOf1.json
│   └── majorityvote_eval_report/
│       └── Oracle_MajorityVote_K1.json
├── oracle_k5/
│   └── ...
├── llm_critic_k5/
│   ├── bestof5_critic_eval_report/
│   │   └── LLMCritic_BestOf5_CriticScore.json
│   ├── gt_eval_bestofk/
│   │   └── LLMCritic_BestOf5_GroundTruthAccuracy.json
│   └── majorityvote_eval_report/
│       └── LLMCritic_MajorityVote_K5.json
└── experiment_summary.csv
```

### Metrics Interpretation

1. **Pass@1 (Oracle)**: 
   - Measures the average accuracy across K independent runs
   - Provides baseline performance and variance estimate
   - Format: `mean ± std`

2. **Best-of-K (Oracle)**:
   - Upper bound: best possible accuracy if we had perfect verification
   - Computed by taking max score across K samples per question
   - Shows improvement potential from better answer selection

3. **Majority Vote (Oracle)**:
   - Accuracy when selecting the most common answer among K samples
   - Robust to individual errors, good for consistent tasks

4. **Best-of-K (LLM Critic)**:
   - Practical performance using LLM as verifier
   - Answer selected based on critic's confidence score
   - Shows real-world effectiveness without ground truth access

5. **Majority Vote (LLM Critic)**:
   - Same as oracle but verifies against ground truth after selection
   - Independent of critic quality (no critic used in aggregation)

## Expected Patterns

Based on typical best-of-K experiments:

1. **Oracle Best-of-K > Oracle Pass@1**: 
   - Shows improvement from having multiple attempts
   - Gap indicates diversity in model outputs

2. **Oracle Best-of-K > LLM Critic Best-of-K**:
   - Oracle provides upper bound
   - Gap indicates critic's verification accuracy

3. **Majority Vote ≈ or > Pass@1**:
   - When K > 1, majority voting often improves over single sample
   - Depends on problem consistency

4. **Scaling with K**:
   - Best-of-K typically improves with larger K
   - Diminishing returns as K increases
   - Computational cost scales linearly with K

## Analysis and Visualization

After running experiments, analyze results:

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load summary
df = pd.read_csv('experiment_results/maze_bestofk/experiment_summary.csv')

# Plot accuracy vs K
fig, ax = plt.subplots(figsize=(10, 6))
for verifier in df['Verifier'].unique():
    subset = df[df['Verifier'] == verifier]
    ax.plot(subset['K'], subset['Best-of-K Accuracy'].astype(float), 
            marker='o', label=f'{verifier} - Best-of-K')
    ax.plot(subset['K'], subset['Majority Vote Accuracy'].astype(float),
            marker='s', label=f'{verifier} - Majority Vote', linestyle='--')

ax.set_xlabel('K (Number of Samples)')
ax.set_ylabel('Accuracy')
ax.set_title('Best-of-K Performance on Maze Dataset')
ax.legend()
ax.grid(True, alpha=0.3)
plt.savefig('experiment_results/maze_bestofk/performance_plot.png', dpi=300)
```

## Experiment Extensions

### Step Verifier (lock-step)

You can enable a synchronous step verifier that drives the model to propose individual moves and validates each move before proceeding. The verifier supports two modes:

- `binary`: critic must reply with an explicit VALID / INVALID (first line). Invalid moves are resampled up to `step_retries` times.
- `detailed`: critic can return a short explanation; that feedback is appended to the next proposer prompt and the model is asked to correct the move.

Enable it by passing `--enable_step_verifier True` and optional parameters:

```bash
python main.py \
   --experiment MAZE_BESTOFK_LLM_CRITIC_PIPELINE \
   --model_config VLLM_QWEN3_CONFIG \
   --log_dir ./results/llm_step_verifier \
   --k 1 \
   --enable_step_verifier True \
   --step_mode detailed \
   --step_max_steps 200 \
   --step_retries 3 \
   --max_concurrent 1
```

The step verifier writes `inference_result_stepverified.jsonl` in the pipeline `log_dir` with fields `trajectory`, `final_answer`, and `is_valid` for each input.

### 1. Different K Values
Edit `K_VALUES` in `run_maze_bestofk_experiment.sh`:
```bash
K_VALUES=(1 2 3 5 10 20)
```

### 2. Different Models
Test with different reasoning/critic models:
```bash
# Use different model for reasoning
python main.py --experiment MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_name meta-llama/Llama-3.1-8B-Instruct ...

# Use different model as critic
python main.py --experiment MAZE_BESTOFK_LLM_CRITIC_PIPELINE \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --critic_model_name Qwen/Qwen2.5-14B-Instruct ...
```

### 3. Different Aggregation Schemes
Extend the pipeline to add:
- Weighted voting (weight by model confidence)
- Ensemble methods (combine multiple critics)
- Self-consistency checking

### 4. Additional Metrics
Add to `aggregator_configs`:
- Token usage analysis
- Latency measurements
- Answer diversity metrics
- Critic agreement rates


### Debug Mode

Run with single sample for debugging:
```bash
python main.py \
    --experiment MAZE_BESTOFK_ORACLE_PIPELINE \
    --model_config VLLM_QWEN3_CONFIG \
    --model_name Qwen/Qwen2.5-7B-Instruct \
    --k 1 \
    --max_concurrent 1 \
    --log_dir ./debug_results
```

