"""Synchronous lock-step StepVerifier component.

The component writes results to `inference_result_stepverified.jsonl` in its output directory.
"""
import logging
import os
import re
from typing import Optional

from tqdm import tqdm

from eureka_ml_insights.configs.config import StepVerifierConfig
from eureka_ml_insights.core.pipeline import Component
from eureka_ml_insights.data_utils.data import JsonLinesWriter

log = logging.getLogger(__name__)


def symbolic_step_verifier(grid, start, goal, actions):
    """Symbolically verify a sequence of actions against a maze.

    Flexible interface: if `grid` is a 2D numpy array it is interpreted with 0 = free, 1 = wall.
    If `grid` is a multi-line ASCII string, the following symbols are parsed:
      - '#': wall (impassable)
      - ' ': open space (passable but not necessarily correct route)
      - 'X': designated correct route cells
      - 'S': start
      - 'E': goal/exit

    Args:
      grid: 2D numpy array OR ASCII maze string.
      start: (row, col) start tuple OR None (if ASCII start inferred).
      goal: (row, col) goal tuple OR None (if ASCII goal inferred).
      actions: list of strings: "UP" | "DOWN" | "LEFT" | "RIGHT".

    Returns dict with:
      valid_steps: list[bool] movement validity (bounds & wall check)
      on_route_steps: list[bool] whether each resulting cell is on the designated 'X' route (or S/E)
      all_valid: bool all steps valid
      all_on_route: bool all visited cells (after each move) lie on 'X' route (or S/E)
      reached_goal: bool final position == goal
      final_position: (row, col)
      parsed: metadata about parsing (dimensions, inferred start/goal)
    """
    route_cells = set()
    parsed_meta = {}

    # Parse ASCII grid if supplied as string
    if isinstance(grid, str):
        lines = [ln for ln in grid.splitlines() if ln.strip() != ""]
        H = len(lines)
        W = max(len(ln) for ln in lines) if lines else 0
        # Build numeric grid (0 = free, 1 = wall)
        import numpy as np  # local import to keep dependency minimal at function scope
        arr = np.ones((H, W), dtype=int)
        inferred_start = None
        inferred_goal = None
        for r, ln in enumerate(lines):
            for c, ch in enumerate(ln):
                if ch == '#':
                    arr[r, c] = 1
                elif ch in {' ', 'X', 'S', 'E'}:
                    arr[r, c] = 0
                    if ch == 'X':
                        route_cells.add((r, c))
                    elif ch == 'S':
                        inferred_start = (r, c)
                        route_cells.add((r, c))
                    elif ch == 'E':
                        inferred_goal = (r, c)
                        route_cells.add((r, c))
        if start is None:
            start = inferred_start
        if goal is None:
            goal = inferred_goal
        grid = arr
        parsed_meta = {
            "height": H,
            "width": W,
            "inferred_start": inferred_start,
            "inferred_goal": inferred_goal,
            "n_route_cells": len(route_cells),
        }
    else:
        # Assume numpy array-like
        import numpy as np
        grid = np.array(grid)
        H, W = grid.shape
        parsed_meta = {"height": H, "width": W, "inferred_start": None, "inferred_goal": None, "n_route_cells": 0}

    if start is None or goal is None:
        raise ValueError("symbolic_step_verifier requires start and goal (could not infer from ASCII).")

    x, y = start
    H, W = grid.shape
    valid_steps = []
    on_route_steps = []
    for a in actions:
        if a == "UP": nx, ny = x - 1, y
        elif a == "DOWN": nx, ny = x + 1, y
        elif a == "LEFT": nx, ny = x, y - 1
        elif a == "RIGHT": nx, ny = x, y + 1
        else:
            valid_steps.append(False)
            on_route_steps.append(False)
            break

        if 0 <= nx < H and 0 <= ny < W and grid[nx, ny] == 0:
            valid_steps.append(True)
            x, y = nx, ny
            on_route_steps.append((x, y) in route_cells if route_cells else True)
        else:
            valid_steps.append(False)
            on_route_steps.append(False)
            break

    success = (x, y) == goal
    return {
        "valid_steps": valid_steps,
        "on_route_steps": on_route_steps,
        "all_valid": all(valid_steps) if valid_steps else False,
        "all_on_route": all(on_route_steps) if on_route_steps else False,
        "reached_goal": success,
        "final_position": (x, y),
        "parsed": parsed_meta,
    }


# Baseline wrapper: separate callable distinct from critic LLM
def baseline_symbolic_step_verifier(grid, start, goal, actions):
    """Baseline verifier independent of critic model."""
    return symbolic_step_verifier(grid, start, goal, actions)


class StepVerifier(Component):
    """step verifier component.

    Simplified assumptions:
    - Input data rows contain a `prompt` key representing the task description.
    - The proposer model will be asked to output the next move wrapped in <move>..</move>
      or the final answer wrapped in <final_answer>..</final_answer>.
    - The critic will be asked to reply with either an explicit VALID / INVALID (binary mode)
      or a paragraph of feedback (detailed mode).
    """

    def __init__(
        self,
        model_config,
        data_loader_config,
        output_dir: str,
        critic_model_config=None,
        max_steps: int = 200,
        retries_per_step: int = 3,
        mode: str = "binary",
        stop_token: str = "</final_answer>",
        chat_mode: bool = False,
    ):
        super().__init__(output_dir)
        # instantiate models and loader
        self.model = model_config.class_name(**model_config.init_args)
        self.critic_model = (
            critic_model_config.class_name(**critic_model_config.init_args)
            if critic_model_config
            else self.model
        )
        self.data_loader = data_loader_config.class_name(**data_loader_config.init_args)
        self.appender = JsonLinesWriter(os.path.join(self.output_dir, "inference_result_stepverified.jsonl"), mode="w")
        self.max_steps = max_steps
        self.retries_per_step = retries_per_step
        self.mode = mode
        self.stop_token = stop_token
        self.model.chat_mode = chat_mode

    @classmethod
    def from_config(cls, config: StepVerifierConfig):
        return cls(
            model_config=config.model_config,
            data_loader_config=config.data_loader_config,
            output_dir=config.output_dir,
            critic_model_config=config.critic_model_config,
            max_steps=config.max_steps,
            retries_per_step=config.retries_per_step,
            mode=config.mode,
            stop_token=config.stop_token,
            chat_mode=config.chat_mode,
        )
    
    #TODO: verifier next action is valid or not
    #TODO: verifier is oracle or not?

    #TODO: 4B 
    def _extract_tag(self, text: Optional[str], tag: str) -> Optional[str]:
        if not text:
            return None
        pattern = re.compile(re.escape(f"<{tag}>") + r"(.*?)" + re.escape(f"</{tag}>"), re.S)
        m = pattern.search(text)
        return m.group(1).strip() if m else None

    def _normalize_move_to_action(self, move: str) -> Optional[str]:
        """Convert natural language move to standardized action string."""
        if not move:
            return None
        move_lower = move.lower().strip()
        if "up" in move_lower:
            return "UP"
        elif "down" in move_lower:
            return "DOWN"
        elif "left" in move_lower:
            return "LEFT"
        elif "right" in move_lower:
            return "RIGHT"
        return None

    def _parse_maze_from_prompt(self, prompt: str) -> tuple[Optional[str], Optional[tuple], Optional[tuple]]:
        """Extract ASCII maze grid, start, and goal from prompt text.
        
        Returns: (grid_string, start_tuple, goal_tuple) or (None, None, None) if not found.
        """
        if not prompt:
            return None, None, None
        
        # Look for maze block - typically between code fences or after "maze:" keyword
        # Common patterns: ```\n<maze>\n``` or "Maze:\n<maze>" or just raw ASCII art
        lines = prompt.split('\n')
        maze_lines = []
        in_maze = False
        
        for i, line in enumerate(lines):
            # Start maze detection
            if not in_maze:
                # Check for explicit markers
                if any(marker in line.lower() for marker in ['maze:', '```', 'grid:']):
                    in_maze = True
                    continue
                # Or detect start of ASCII maze (contains # and spaces)
                if '#' in line and (' ' in line or 'S' in line or 'E' in line):
                    in_maze = True
                    maze_lines.append(line)
            else:
                # Stop on closing fence or empty line after maze content
                if line.strip() == '```' or (not line.strip() and len(maze_lines) > 2):
                    break
                # Accumulate maze lines (contain maze chars)
                if any(c in line for c in ['#', ' ', 'X', 'S', 'E']) or not line.strip():
                    maze_lines.append(line)
                elif maze_lines:  # non-maze line after we started collecting
                    break
        
        if not maze_lines:
            return None, None, None
        
        # Build grid string
        grid_str = '\n'.join(maze_lines)
        
        # The symbolic_step_verifier will infer start/goal from 'S' and 'E' in the grid
        return grid_str, None, None

    def _is_valid_response(self, critic_response: str) -> tuple[bool, str]:
        """Parse critic response to determine validity. Returns (is_valid, feedback)"""
        if not critic_response:
            return False, "No critic response"
        cr = critic_response.lower()
        if self.mode == "binary":
            # look for explicit valid/invalid tokens
            if "valid" in cr and "invalid" not in cr:
                return True, ""
            if "invalid" in cr:
                # try to extract a reason after ':' or '-'
                reason = critic_response.split("\n", 1)[-1]
                return False, reason.strip()
            # also accept yes/no
            if "yes" in cr and "no" not in cr:
                return True, ""
            if "no" in cr:
                return False, ""
            # default conservative
            return False, "unclear"
        else:
            # detailed mode: if critic mentions invalid keywords, mark invalid
            if "invalid" in cr or "not valid" in cr or "illegal" in cr or "cannot" in cr:
                return False, critic_response
            return True, critic_response

    def run(self):
        # create/overwrite the output file
        with self.appender as appender:
            pass

        with self.data_loader as loader, self.appender as appender:
            for record, model_inputs, model_args, model_kwargs in tqdm(loader, desc="StepVerifier"):
                uid = record.get("uid")
                data_point_id = record.get("data_point_id")
                history = []
                trajectory = []
                final_answer = None
                is_valid = True

                # starting prompt
                base_prompt = model_inputs.get("prompt", record.get("prompt", ""))

                baseline_latest = None  # track last symbolic baseline eval
                action_sequence = []  # accumulated normalized actions for symbolic verifier
                
                # Track detailed step-by-step information for logging
                step_details = []  # list of dicts with step info
                critic_history = []  # all critic responses

                # Parse maze info once from prompt
                grid_str, start_pos, goal_pos = self._parse_maze_from_prompt(base_prompt)
                if grid_str:
                    log.debug(f"UID {uid}: parsed maze from prompt ({len(grid_str)} chars)")
                else:
                    log.debug(f"UID {uid}: no maze found in prompt, symbolic baseline disabled")

                for step in range(self.max_steps):
                    # craft proposer prompt: include base prompt + previous moves + instruction to emit <move>...</move> or <final_answer>
                    moves_context = "\n".join([f"<move>{m}</move>" for m in trajectory])
                    proposer_prompt = (
                        base_prompt
                        + "\n\n" + moves_context
                        + "\n\nPlease propose the next move wrapped in <move>...</move>."
                        + " If the path is complete, return the final answer wrapped in <final_answer>...</final_answer>."
                    )

                    # ask model to propose
                    proposer_input = {"prompt": proposer_prompt}
                    proposer_resp = self.model.generate(proposer_input, *model_args, **model_kwargs)
                    proposer_text = proposer_resp.get("model_output")

                    # try extract final answer
                    fa = self._extract_tag(proposer_text, "final_answer")
                    if fa is not None:
                        final_answer = fa
                        # accept final answer if critic (optional) says it's ok
                        break

                    move = self._extract_tag(proposer_text, "move")
                    if move is None:
                        # malformed proposal -> treat as invalid
                        is_valid = False
                        feedback = "malformed_proposal"
                        log.debug(f"UID {uid}: proposer returned no <move> tag")
                        # resample a few times
                        retries = 0
                        while retries < self.retries_per_step and move is None:
                            proposer_resp = self.model.generate(proposer_input, *model_args, **model_kwargs)
                            proposer_text = proposer_resp.get("model_output")
                            move = self._extract_tag(proposer_text, "move")
                            retries += 1
                        if move is None:
                            is_valid = False
                            break

                    # normalize move to action
                    action = self._normalize_move_to_action(move)
                    if action is None:
                        log.debug(f"UID {uid}: could not normalize move '{move}' to action")
                        # treat as invalid but continue with critic validation

                    ## 

                    # validate move via critic
                    critic_prompt = (
                        f"Given the task and the proposed move below, reply with 'VALID' or 'INVALID' in the first line."
                        + " If invalid, provide a short explanation on the following lines.\n\n"
                        + f"Task:\n{base_prompt}\n\nProposed move:\n{move}\n"
                    )
                    critic_input = {"prompt": critic_prompt}
                    critic_resp = self.critic_model.generate(critic_input)
                    critic_text = critic_resp.get("model_output")
                    print("CriticResponse:", critic_text)
                    print("\n---\n")
                    valid, feedback = self._is_valid_response(critic_text)
                    
                    # Save critic response
                    critic_history.append({
                        "step": step,
                        "move": move,
                        "action": action,
                        "critic_response": critic_text,
                        "valid": valid,
                        "feedback": feedback,
                    })

                    # symbolic baseline (only if we parsed maze info)
                    step_baseline = None
                    if grid_str is not None and action is not None:
                        try:
                            test_actions = action_sequence + [action]
                            baseline_latest = baseline_symbolic_step_verifier(
                                grid_str, start_pos, goal_pos, test_actions
                            )
                            step_baseline = baseline_latest.copy()
                            log.debug(f"UID {uid} step {step}: symbolic baseline = {baseline_latest.get('all_valid')}, reached_goal = {baseline_latest.get('reached_goal')}")
                        except Exception as _e:
                            # swallow baseline errors to avoid impacting main loop
                            baseline_latest = {"error": str(_e)}
                            step_baseline = baseline_latest.copy()
                            log.debug(f"UID {uid}: symbolic baseline error: {_e}")

                    if not valid:
                        # invalid move: either resample or include feedback and resample
                        retries = 0
                        accepted = False
                        while retries < self.retries_per_step and not accepted:
                            # if detailed mode, append feedback to next proposer prompt
                            if self.mode == "detailed" and feedback:
                                proposer_prompt = proposer_prompt + f"\n\nCritic feedback: {feedback}\nPlease propose a corrected move wrapped in <move>...</move>."
                            proposer_input = {"prompt": proposer_prompt}
                            proposer_resp = self.model.generate(proposer_input, *model_args, **model_kwargs)
                            proposer_text = proposer_resp.get("model_output")
                            move = self._extract_tag(proposer_text, "move")
                            if move is None:
                                retries += 1
                                continue
                            action = self._normalize_move_to_action(move)
                            # re-validate
                            critic_input = {"prompt": critic_prompt.replace("Proposed move:\n", f"Proposed move:\n{move}\n")}
                            critic_resp = self.critic_model.generate(critic_input)
                            critic_text = critic_resp.get("model_output")
                            valid, feedback = self._is_valid_response(critic_text)
                            # update baseline on each retry if possible
                            if grid_str is not None and action is not None:
                                try:
                                    test_actions = action_sequence + [action]
                                    baseline_latest = baseline_symbolic_step_verifier(
                                        grid_str, start_pos, goal_pos, test_actions
                                    )
                                except Exception as _e:
                                    baseline_latest = {"error": str(_e)}
                            if valid:
                                accepted = True
                            else:
                                retries += 1

                        if not accepted:
                            is_valid = False
                            break

                    # accepted move
                    trajectory.append(move)
                    history.append(move)
                    if action is not None:
                        action_sequence.append(action)
                    
                    # Log this step's details
                    step_details.append({
                        "step": step,
                        "move": move,
                        "action": action,
                        "valid": valid,
                        "symbolic_baseline": step_baseline,
                    })

                # after loop, if final_answer wasn't set but we have moves, ask model to produce final answer
                if final_answer is None:
                    final_prompt = base_prompt + "\n\n" + "\n".join([f"<move>{m}</move>" for m in trajectory]) + "\n\nPlease provide the final answer wrapped in <final_answer>...</final_answer>."
                    fa_resp = self.model.generate({"prompt": final_prompt})
                    final_answer = self._extract_tag(fa_resp.get("model_output"), "final_answer") or fa_resp.get("model_output")

                # Build output record: start with original record, then add verifier fields
                out = dict(record)
                out.update({
                    "model_output": final_answer,
                    "trajectory": trajectory,
                    "final_answer": final_answer,
                    "is_valid": is_valid,
                    "symbolic_baseline": baseline_latest,  # final symbolic state
                    "step_details": step_details,  # step-by-step symbolic results
                    "critic_history": critic_history,  # all critic interactions
                    "num_steps": len(trajectory),
                    "action_sequence": action_sequence,  # normalized actions
                })
                # Ensure expected usage-related columns exist for downstream transforms
                if "usage" not in out:
                    out["usage"] = {}
                if "n_output_tokens" not in out:
                    out["n_output_tokens"] = None
                if "response_time" not in out:
                    out["response_time"] = None
                appender.write(out)
