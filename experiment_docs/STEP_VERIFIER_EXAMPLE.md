# Step Verifier Example

This document shows how to run the maze experiment with the new synchronous lock-step step verifier.

## Quick Start (Binary Mode)

Run with binary feedback (critic replies VALID/INVALID):

```bash
python main.py \
  --experiment MAZE_BESTOFK_ORACLE_PIPELINE \
  --model_config DIRECT_OPENAI_CONFIG \
  --model_name qwen/qwen2.5-7b-instruct \
  --api_base https://integrate.api.nvidia.com/v1 \
  --api_key $NVIDIA_API_KEY \
  --log_dir ./logs/MAZE_STEP_VERIFIER_BINARY \
  --k 1 \
  --enable_step_verifier True \
  --step_mode binary \
  --step_max_steps 50 \
  --step_retries 3 \
  --max_concurrent 1
```

## Detailed Mode

Run with detailed feedback (critic provides text explanations that are appended to proposer context):

```bash
python main.py \
  --experiment MAZE_BESTOFK_LLM_CRITIC_PIPELINE \
  --model_config DIRECT_OPENAI_CONFIG \
  --model_name qwen/qwen2.5-7b-instruct \
  --api_base https://integrate.api.nvidia.com/v1 \
  --api_key $NVIDIA_API_KEY \
  --log_dir ./logs/MAZE_STEP_VERIFIER_DETAILED \
  --k 1 \
  --enable_step_verifier True \
  --step_mode detailed \
  --step_max_steps 50 \
  --step_retries 3 \
  --max_concurrent 1
```

## How It Works

1. **Proposer**: The model is prompted with the task + accumulated trajectory. It must output the next move wrapped in `<move>...</move>` or the final answer in `<final_answer>...</final_answer>`.

2. **Critic**: Each proposed move is sent to a critic (can be the same model). The critic returns:
   - **Binary Mode**: "VALID" or "INVALID" (first line) with optional short reason.
   - **Detailed Mode**: A paragraph of feedback explaining why the move is invalid (if it's invalid).

3. **Resampling**: If the critic marks a move as invalid:
   - In **binary mode**, the proposer is asked again (up to `step_retries` attempts) without extra feedback.
   - In **detailed mode**, the critic's feedback is appended to the proposer's prompt, and the model is asked to propose a corrected move.

4. **Accepted Moves**: Only valid moves are added to the trajectory. The process continues until:
   - A `<final_answer>` is detected, or
   - The max steps limit is reached, or
   - The model fails to produce a valid move after retries.

## Output

The step verifier writes results to `step_verifier/inference_result_stepverified.jsonl` with fields:
- `uid`: unique identifier from the input
- `data_point_id`: data point identifier
- `trajectory`: list of accepted moves
- `final_answer`: extracted final answer (if any)
- `is_valid`: True if the trajectory completed without exceeding retries

## Comparison with Best-of-K

The standard best-of-K pipeline samples K independent trajectories in parallel and selects the best one (oracle or critic-based). The step verifier, in contrast, produces a single trajectory in a lock-step fashion with synchronous validation at each move. This can be more efficient when the task requires sequential reasoning and the model is prone to invalid moves that need correction.

## Example Results

After running the experiment, check the logs:

```bash
cat logs/MAZE_STEP_VERIFIER_BINARY/step_verifier/inference_result_stepverified.jsonl | head -n 1 | python3 -m json.tool
```

You should see an entry like:

```json
{
  "uid": 5,
  "data_point_id": 5,
  "trajectory": [
    "Start at position (10, 6) and move up",
    "At (9, 6), turn right and move",
    "At (9, 7), continue moving up",
    "..."
  ],
  "final_answer": "4",
  "is_valid": true
}
```

## Tips

- For maze tasks, the step verifier is most useful if you prompt the model to break down the path into individual moves rather than generating the full trajectory at once.
- If you notice the critic is too strict (or too lenient), consider adjusting the critic prompt in `step_verifier.py`.
- You can use the same model for both proposer and critic (`model_config`) or a different model for the critic by passing `--eval_model_config` (for LLM critic pipelines).

## Limitations

- The step verifier assumes the model can produce well-formed `<move>` and `<final_answer>` tags. If the model often produces malformed output, the verifier will retry but may fail after `step_retries`.
- For tasks with very long trajectories (hundreds of moves), the context window may become a limiting factor.
- The synchronous lock-step approach is slower than parallel sampling (best-of-K), so it's best suited for tasks where move validation is critical and parallel sampling doesn't improve results.
