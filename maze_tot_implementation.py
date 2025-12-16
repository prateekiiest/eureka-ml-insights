# Maze Tree of Thought Implementation
# Based on the princeton-nlp/tree-of-thought-llm Game24 implementation

import re
import os
from typing import Dict, List, Any

# Import the maze prompts we created
from maze_prompts import (
    maze_standard_prompt,
    maze_cot_prompt, 
    maze_propose_prompt,
    maze_value_prompt,
    maze_value_last_step_prompt
)

def get_current_position(y: str) -> str:
    """Extract current position from trajectory string"""
    if not y.strip():
        return "start"
    lines = y.strip().split('\n')
    for line in reversed(lines):
        if "position" in line.lower() or "at (" in line:
            # Extract position coordinates
            match = re.search(r'\((\d+,\s*\d+)\)', line)
            if match:
                return match.group(1)
    return "unknown"

def get_moves_so_far(y: str) -> List[str]:
    """Extract sequence of moves from trajectory"""
    moves = []
    lines = y.strip().split('\n')
    for line in lines:
        for move in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
            if move in line.upper():
                moves.append(move)
    return moves

class MazeToTTask:
    """
    Tree of Thought task for Maze Navigation
    
    Input (x): A maze description with start (S) and end (E) positions
    Output (y): A trajectory of moves to reach the goal
    Reward (r): 0 or 1, depending on whether the path reaches the goal
    """
    
    def __init__(self, file='maze_data.txt'):
        self.data = []
        self.cache_proposals = True
        # Load maze data if available
        if os.path.exists(file):
            with open(file, 'r') as f:
                self.data = [line.strip() for line in f.readlines()]

    @staticmethod
    def standard_prompt_wrap(x: str, y: str = '') -> str:
        return maze_standard_prompt.format(input=x) + y

    @staticmethod
    def cot_prompt_wrap(x: str, y: str = '') -> str:
        return maze_cot_prompt.format(input=x) + y

    @staticmethod  
    def propose_prompt_wrap(x: str, y: str = '') -> str:
        current_pos = get_current_position(y if y else "start position")
        if "goal" in y.lower() or "reached" in y.lower():
            # Already reached goal, propose final answer
            prompt = maze_cot_prompt.format(input=x) + y + "\nGive the final answer:"
        else:
            # Propose next moves from current position
            prompt = maze_propose_prompt.format(input=f"maze at position {current_pos}") + y
        return prompt

    @staticmethod
    def value_prompt_wrap(x: str, y: str = '') -> str:
        current_pos = get_current_position(y if y else "start position")
        # Extract goal position from maze (look for 'E')
        goal_pos = "goal position"  # This would be extracted from maze parsing
        return maze_value_prompt.format(input=f"Current: {current_pos}, Goal: {goal_pos}")

    @staticmethod
    def value_last_step_prompt_wrap(x: str, y: str = '') -> str:
        # Extract the sequence of moves from trajectory
        moves = get_moves_so_far(y)
        move_sequence = ", ".join(moves)
        return maze_value_last_step_prompt.format(input=x, answer=move_sequence)

    def get_value(self, x: str, y: str, n_evaluate_sample: int) -> float:
        """Evaluate the value of current state y for problem x"""
        value_prompt = self.value_prompt_wrap(x, y)
        # This would call the LLM to evaluate the state
        # For now, return a placeholder heuristic based on progress
        
        if "impossible" in y.lower():
            return 0.001  # Very low value for impossible states
        elif "likely" in y.lower():
            return 0.5    # Medium value for likely states  
        elif "sure" in y.lower() or "goal" in y.lower():
            return 1.0    # High value for certain/goal states
        else:
            return 0.3    # Default medium-low value

    def is_terminal(self, y: str) -> bool:
        """Check if trajectory y represents a terminal state"""
        return any(keyword in y.lower() for keyword in ['goal', 'reached', 'final answer', 'complete'])

    def get_proposals(self, x: str, y: str) -> List[str]:
        """Generate proposal moves from current state"""
        propose_prompt = self.propose_prompt_wrap(x, y)
        # This would call the LLM to generate proposals
        # For now, return example proposals
        if self.is_terminal(y):
            return []
        
        # Example proposals based on typical maze moves
        proposals = [
            y + "\nMove UP to next position",
            y + "\nMove DOWN to next position", 
            y + "\nMove LEFT to next position",
            y + "\nMove RIGHT to next position"
        ]
        return proposals

# Example usage functions for integration with the existing framework
def maze_tot_bfs_search(task: MazeToTTask, x: str, b: int = 3, t: int = 10) -> Dict[str, Any]:
    """
    Breadth-First Search for Tree of Thought on maze navigation
    
    Args:
        task: MazeToTTask instance
        x: Input maze description
        b: Branching factor (number of proposals to consider at each step)
        t: Maximum number of steps
    
    Returns:
        Dictionary with best trajectory and success status
    """
    ys = ['']  # Start with empty trajectory
    
    for step in range(t):
        new_ys = []
        for y in ys:
            if task.is_terminal(y):
                new_ys.append(y)
                continue
                
            # Get proposals for current state
            proposals = task.get_proposals(x, y)[:b]  # Take top b proposals
            
            # Evaluate each proposal
            proposal_values = []
            for proposal in proposals:
                value = task.get_value(x, proposal, n_evaluate_sample=1)
                proposal_values.append((proposal, value))
            
            # Sort by value and take top candidates
            proposal_values.sort(key=lambda x: x[1], reverse=True)
            for proposal, _ in proposal_values[:b]:
                new_ys.append(proposal)
        
        ys = new_ys[:b]  # Keep only top b candidates
        
        # Check if any trajectory reached the goal
        for y in ys:
            if task.is_terminal(y):
                return {'trajectory': y, 'success': True, 'steps': step + 1}
    
    # Return best trajectory even if not terminal
    if ys:
        best_y = max(ys, key=lambda y: task.get_value(x, y, 1))
        return {'trajectory': best_y, 'success': False, 'steps': t}
    
    return {'trajectory': '', 'success': False, 'steps': t}

# Template for ToT prompt that can be used in tot.jinja
maze_tot_template = '''{{prompt}}

I'll solve this maze using Tree of Thought reasoning, considering multiple paths and evaluating their potential.

Current State Analysis:
{current_analysis}

Possible Next Steps:
{proposals}

Value Evaluation:
{value_assessment}

Selected Path:
{selected_step}

Final Answer: {final_moves}
'''