"""
Tree of Thought Search Component for Maze Navigation

This implements proper Tree of Thought search following the princeton-nlp implementation,
using the propose/value methodology instead of just prompting.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm

from eureka_ml_insights.core import Component
from eureka_ml_insights.configs.config import ComponentConfig
from eureka_ml_insights.data_utils import DataLoader, MMDataLoader


log = logging.getLogger(__name__)


@dataclass
class ToTSearchConfig(ComponentConfig):
    """Configuration for Tree of Thought Search component"""
    
    # Search parameters
    branching_factor: int = 3  # Number of proposals to consider at each step
    max_depth: int = 10       # Maximum search depth
    search_method: str = "bfs"  # "bfs" or "dfs"
    
    # Value thresholds
    sure_threshold: float = 0.8    # Threshold for "sure" states
    likely_threshold: float = 0.5  # Threshold for "likely" states
    impossible_threshold: float = 0.2  # Below this is "impossible"


class ToTSearchComponent(Component):
    """
    Tree of Thought Search component that implements proper ToT methodology.
    
    Unlike simple ToT prompting, this performs actual tree search using:
    1. Propose function to generate candidate next steps
    2. Value function to evaluate intermediate states  
    3. Search algorithm (BFS/DFS) to explore the tree
    """
    
    def __init__(
        self,
        output_dir: str,
        model_config=None,
        data_loader_config=None, 
        branching_factor: int = 3,
        max_depth: int = 10,
        search_method: str = "bfs",
        **kwargs
    ):
        super().__init__(output_dir)
        self.model_config = model_config
        self.data_loader_config = data_loader_config
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.search_method = search_method
        
        # Initialize model for proposals and value evaluation
        if model_config:
            self.model = model_config.class_name(**model_config.init_args)
        else:
            self.model = None
        
        # Initialize data loader
        if data_loader_config:
            self.data_loader = data_loader_config.class_name(**data_loader_config.init_args)
    
    @classmethod
    def from_config(cls, config):
        """Create ToTSearchComponent from configuration."""
        return cls(
            output_dir=config.output_dir,
            model_config=config.model_config,
            data_loader_config=config.data_loader_config,
            branching_factor=getattr(config, 'branching_factor', 3),
            max_depth=getattr(config, 'max_depth', 10),
            search_method=getattr(config, 'search_method', 'bfs'),
        )

    def propose_next_steps(self, maze_input: str, current_trajectory: str) -> List[str]:
        """
        Generate candidate next steps using the propose prompt.
        
        Args:
            maze_input: Original maze problem
            current_trajectory: Current partial solution
            
        Returns:
            List of candidate next steps/moves
        """
        # Import maze prompts
        import sys
        sys.path.append('/home/ganesh/eureka-ml-insights')
        from maze_prompts import maze_propose_prompt
        
        # Build propose prompt
        if current_trajectory.strip():
            current_pos = self._extract_current_position(current_trajectory)
        else:
            current_pos = "start position"
            
        prompt = maze_propose_prompt.format(input=f"{maze_input}\nCurrent: {current_pos}")
        
        # Generate proposals
        response = self.model.generate({"prompt": prompt})
        
        # Parse proposals from response
        proposals = self._parse_proposals(response.get("model_output", ""))
        
        return proposals[:self.branching_factor]

    def evaluate_state(self, maze_input: str, trajectory: str) -> float:
        """
        Evaluate the value/quality of current state using value prompt.
        
        Args:
            maze_input: Original maze problem
            trajectory: Current partial solution
            
        Returns:
            Float value between 0 and 1
        """
        # Import maze prompts
        import sys
        sys.path.append('/home/ganesh/eureka-ml-insights')  
        from maze_prompts import maze_value_prompt
        
        # Extract current position and goal
        current_pos = self._extract_current_position(trajectory)
        goal_pos = self._extract_goal_position(maze_input)
        
        prompt = maze_value_prompt.format(
            input=f"Current: {current_pos}, Goal: {goal_pos}"
        )
        
        # Generate evaluation
        response = self.model.generate({"prompt": prompt})
        evaluation = response.get("model_output", "").lower()
        
        # Convert to numeric value
        if "sure" in evaluation:
            return 0.9
        elif "likely" in evaluation:
            return 0.6
        elif "impossible" in evaluation:
            return 0.1
        else:
            return 0.4  # Default moderate value

    def is_terminal(self, trajectory: str) -> bool:
        """Check if trajectory represents a complete solution"""
        trajectory_lower = trajectory.lower()
        return any(keyword in trajectory_lower for keyword in [
            "final answer", "reached goal", "solution:", "answer:"
        ])

    def bfs_search(self, maze_input: str) -> Dict[str, Any]:
        """
        Breadth-First Search implementation of Tree of Thought.
        
        Args:
            maze_input: The maze problem to solve
            
        Returns:
            Dictionary with best trajectory and metadata
        """
        # Initialize search
        candidates = [{"trajectory": "", "value": 0.5, "depth": 0}]
        best_terminal = None
        best_value = 0.0
        
        for depth in range(self.max_depth):
            if not candidates:
                break
                
            new_candidates = []
            
            for candidate in candidates:
                trajectory = candidate["trajectory"]
                
                # Check if terminal
                if self.is_terminal(trajectory):
                    if candidate["value"] > best_value:
                        best_terminal = candidate
                        best_value = candidate["value"]
                    continue
                
                # Generate proposals for this candidate
                try:
                    proposals = self.propose_next_steps(maze_input, trajectory)
                    
                    # Evaluate each proposal
                    for proposal in proposals:
                        new_trajectory = trajectory + "\n" + proposal if trajectory else proposal
                        value = self.evaluate_state(maze_input, new_trajectory)
                        
                        # Only keep promising candidates
                        if value > 0.2:  # impossible_threshold
                            new_candidates.append({
                                "trajectory": new_trajectory,
                                "value": value, 
                                "depth": depth + 1
                            })
                            
                except Exception as e:
                    log.warning(f"Error in proposal generation: {e}")
                    continue
            
            # Keep only top candidates for next iteration
            new_candidates.sort(key=lambda x: x["value"], reverse=True)
            candidates = new_candidates[:self.branching_factor * 2]
            
            log.debug(f"Depth {depth}: {len(candidates)} candidates")
        
        # Return best result
        if best_terminal:
            return {
                "trajectory": best_terminal["trajectory"],
                "final_answer": self._extract_final_answer(best_terminal["trajectory"]),
                "search_successful": True,
                "best_value": best_terminal["value"],
                "search_depth": best_terminal["depth"]
            }
        elif candidates:
            # Return best non-terminal candidate
            best_candidate = max(candidates, key=lambda x: x["value"])
            return {
                "trajectory": best_candidate["trajectory"],
                "final_answer": self._extract_final_answer(best_candidate["trajectory"]),
                "search_successful": False,
                "best_value": best_candidate["value"],
                "search_depth": best_candidate["depth"]
            }
        else:
            return {
                "trajectory": "",
                "final_answer": "",
                "search_successful": False,
                "best_value": 0.0,
                "search_depth": 0
            }

    def run(self):
        """Execute Tree of Thought search on all data samples"""
        results = []
        
        with self.data_loader as loader:
            for record in tqdm(loader, desc="ToT Search"):
                # Record is a tuple: (data, model_inputs, model_args, model_kwargs)
                data, model_inputs, model_args, model_kwargs = record
                
                maze_input = data.get("prompt", "")
                uid = data.get("uid")
                data_point_id = data.get("data_point_id")
                
                log.info(f"Processing UID {uid}: ToT search")
                
                # Perform Tree of Thought search
                if self.search_method == "bfs":
                    result = self.bfs_search(maze_input)
                else:
                    result = self.bfs_search(maze_input)  # Only BFS implemented for now
                
                # Package result
                output_record = {
                    "uid": uid,
                    "data_point_id": data_point_id, 
                    "prompt": maze_input,
                    "model_output": result["final_answer"],
                    "tot_trajectory": result["trajectory"],
                    "tot_search_successful": result["search_successful"],
                    "tot_best_value": result["best_value"],
                    "tot_search_depth": result["search_depth"],
                    "tot_method": "bfs"
                }
                
                results.append(output_record)
                
                # Log progress
                if len(results) % 10 == 0:
                    success_rate = sum(1 for r in results if r["tot_search_successful"]) / len(results)
                    log.info(f"Processed {len(results)} samples, success rate: {success_rate:.2%}")
        
        # Save results
        output_file = os.path.join(self.output_dir, "tot_search_results.jsonl")
        os.makedirs(self.output_dir, exist_ok=True)
        
        with open(output_file, 'w') as f:
            for result in results:
                f.write(json.dumps(result) + "\n")
        
        log.info(f"ToT search completed. Results saved to {output_file}")
        
        # Log final statistics
        total_samples = len(results)
        successful_searches = sum(1 for r in results if r["tot_search_successful"])
        avg_depth = sum(r["tot_search_depth"] for r in results) / total_samples
        avg_value = sum(r["tot_best_value"] for r in results) / total_samples
        
        log.info(f"ToT Search Summary:")
        log.info(f"  Total samples: {total_samples}")
        log.info(f"  Successful searches: {successful_searches} ({successful_searches/total_samples:.2%})")
        log.info(f"  Average search depth: {avg_depth:.1f}")
        log.info(f"  Average best value: {avg_value:.3f}")

    def _extract_current_position(self, trajectory: str) -> str:
        """Extract current position from trajectory"""
        if not trajectory.strip():
            return "(start)"
        
        # Look for position indicators in trajectory
        lines = trajectory.split('\n')
        for line in reversed(lines):
            if 'position' in line.lower() or 'at (' in line:
                import re
                match = re.search(r'\((\d+,?\s*\d+)\)', line)
                if match:
                    return f"({match.group(1)})"
        
        return "(current)"

    def _extract_goal_position(self, maze_input: str) -> str:
        """Extract goal position from maze"""
        # Look for 'E' in maze representation
        lines = maze_input.split('\n')
        for i, line in enumerate(lines):
            if 'E' in line:
                col = line.index('E')
                return f"({i},{col})"
        return "(goal)"

    def _parse_proposals(self, response: str) -> List[str]:
        """Parse proposal moves from model response"""
        if not response:
            return []
        
        proposals = []
        lines = response.split('\n')
        
        for line in lines:
            line = line.strip()
            if any(direction in line.upper() for direction in ['UP', 'DOWN', 'LEFT', 'RIGHT']):
                # Extract the move description
                proposals.append(line)
        
        # If no structured proposals found, try to extract individual moves
        if not proposals:
            for direction in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
                if direction in response.upper():
                    proposals.append(f"Move {direction}")
        
        return proposals[:5]  # Limit to reasonable number

    def _extract_final_answer(self, trajectory: str) -> str:
        """Extract final answer from trajectory"""
        if not trajectory:
            return ""
        
        # Look for explicit final answer
        lines = trajectory.split('\n')
        for line in lines:
            if 'final answer' in line.lower() or 'answer:' in line.lower():
                # Extract everything after the colon
                if ':' in line:
                    return line.split(':', 1)[1].strip()
        
        # If no explicit final answer, extract sequence of moves
        moves = []
        for line in lines:
            for direction in ['UP', 'DOWN', 'LEFT', 'RIGHT']:
                if direction in line.upper():
                    moves.append(direction)
        
        if moves:
            return ', '.join(moves)
        
        return trajectory.strip()