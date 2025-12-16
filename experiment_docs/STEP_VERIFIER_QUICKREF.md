# Step Verifier - Quick Reference

## What is it?

A **synchronous lock-step verifier** that generates trajectories one move at a time, with each move validated by a critic before proceeding. Unlike Best-of-K (which samples K full trajectories in parallel), the step verifier produces a single trajectory with move-by-move validation.

## When to use it?

- Tasks requiring **sequential reasoning** where invalid moves can derail the entire solution
- When **move validation** is critical (e.g., maze navigation, game playing, code generation)
- You want to **incorporate feedback** into the generation process
- You prefer **quality over quantity** (1 carefully validated trajectory vs K unchecked ones)

## Usage

### Minimal Example

```bash
python main.py \
  --experiment MAZE_BESTOFK_ORACLE_PIPELINE \
  --model_config DIRECT_OPENAI_CONFIG \
  --model_name qwen/qwen2.5-7b-instruct \
  --api_base https://integrate.api.nvidia.com/v1 \
  --api_key $NVIDIA_API_KEY \
  --log_dir ./logs/step_verifier_test \
  --k 1 \
  --enable_step_verifier True \
  --step_mode binary \
  --max_concurrent 1
```

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--enable_step_verifier` | `False` | Enable/disable step verifier |
| `--step_mode` | `"binary"` | `"binary"` (VALID/INVALID) or `"detailed"` (with feedback) |
| `--step_max_steps` | `200` | Maximum steps per trajectory |
| `--step_retries` | `3` | Resampling attempts per invalid move |

## Modes

### Binary Mode
- Critic replies with "VALID" or "INVALID" (first line)
- Invalid moves are resampled without additional context
- **Use when**: Simple validation is sufficient

### Detailed Mode
- Critic provides textual feedback explaining why a move is invalid
- Feedback is appended to the proposer's next prompt
- Model is asked to propose a corrected move
- **Use when**: Model can benefit from error explanations

## Output

Results in `step_verifier/inference_result_stepverified.jsonl`:

```json
{
  "uid": 5,
  "data_point_id": 5,
  "trajectory": ["move1", "move2", "..."],
  "final_answer": "4",
  "is_valid": true
}
```

## How Moves are Parsed

The proposer must output moves wrapped in XML-style tags:

**Next move:**
```
<move>Start at position (10, 6) and move up</move>
```

**Final answer:**
```
<final_answer>4</final_answer>
```

You can add `</move>` as a stop token in the model config to make parsing more reliable.

## Comparison: Step Verifier vs Best-of-K

| | Step Verifier | Best-of-K |
|---|---|---|
| **Trajectories** | 1 (step-by-step) | K (parallel) |
| **Validation** | Synchronous (each move) | Post-hoc (after generation) |
| **Feedback** | Incorporated in context | Not used |
| **Speed** | Slower (sequential) | Faster (parallel) |
| **Cost** | More API calls per trajectory | Fewer calls per trajectory |
| **Best for** | Sequential tasks with move validation | Multiple attempts, select best |

## Tips

1. **Start with binary mode** - simpler and faster
2. **Adjust `step_retries`** - higher values give more chances to correct errors
3. **Monitor `is_valid`** - if many trajectories are marked invalid, increase retries or improve prompts
4. **Use same model for critic** - unless you have a specialized validator model
5. **Tune `step_max_steps`** - set based on expected trajectory length

## Limitations

- **Slower**: Sequential generation + validation + resampling
- **More API calls**: Each move requires proposer + critic calls
- **Assumes well-formed output**: Model must produce valid `<move>` tags
- **Context window**: Long trajectories may hit limits

## Example Results

After running, check the output:

```bash
# View first result
head -n 1 logs/step_verifier_test/step_verifier/inference_result_stepverified.jsonl | python3 -m json.tool

# Count valid vs invalid trajectories
jq -r '.is_valid' logs/step_verifier_test/step_verifier/inference_result_stepverified.jsonl | sort | uniq -c
```

## Documentation

- **Implementation details**: `experiment_docs/STEP_VERIFIER_IMPLEMENTATION.md`
- **Extended examples**: `experiment_docs/STEP_VERIFIER_EXAMPLE.md`
- **Code**: `eureka_ml_insights/core/step_verifier.py`
- **Config**: `eureka_ml_insights/configs/config.py` (StepVerifierConfig)

---

**Status**: ✅ Ready to use  
**Tested**: ✅ Import, config, integration verified  
**Date**: November 6, 2025
