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
    
    # Search parameters - optimized for performance
    branching_factor: int = 2  # Reduced from 3 to 2 for better performance
    max_depth: int = 6        # Reduced from 10 to 6 for faster search
    search_method: str = "bfs"  # "bfs", "beam", or "dfs"
    
    # Value thresholds
    sure_threshold: float = 0.8    # Threshold for "sure" states
    likely_threshold: float = 0.5  # Threshold for "likely" states
    impossible_threshold: float = 0.3  # Increased from 0.2 for better pruning
    
    # Performance optimization settings
    early_termination: bool = True  # Stop when high-confidence solution found
    cache_evaluations: bool = True  # Cache state evaluations
    max_candidates_per_level: int = 3  # Limit candidates per search level
    beam_width: int = 2  # Fixed beam width for beam search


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
        branching_factor: int = 2,  # Reduced default
        max_depth: int = 6,         # Reduced default
        search_method: str = "bfs",
        early_termination: bool = True,
        cache_evaluations: bool = True,
        max_candidates_per_level: int = 3,
        beam_width: int = 2,  # Added beam width parameter
        **kwargs
    ):
        super().__init__(output_dir)
        self.model_config = model_config
        self.data_loader_config = data_loader_config
        self.branching_factor = branching_factor
        self.max_depth = max_depth
        self.search_method = search_method
        self.early_termination = early_termination
        self.cache_evaluations = cache_evaluations
        self.max_candidates_per_level = max_candidates_per_level
        self.beam_width = beam_width
        
        # Initialize caches for performance
        self.evaluation_cache = {} if cache_evaluations else None
        self.proposal_cache = {} if cache_evaluations else None
        
        # Decision tree tracking for comprehensive logging
        self.decision_tree = []
        self.search_stats = {
            "nodes_explored": 0,
            "evaluations_performed": 0,
            "branches_pruned": 0,
            "cache_hits": 0,
            "ascii_mazes_extracted": 0
        }
        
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
            branching_factor=getattr(config, 'branching_factor', 2),
            max_depth=getattr(config, 'max_depth', 6),
            search_method=getattr(config, 'search_method', 'bfs'),
            early_termination=getattr(config, 'early_termination', True),
            cache_evaluations=getattr(config, 'cache_evaluations', True),
            max_candidates_per_level=getattr(config, 'max_candidates_per_level', 3),
            beam_width=getattr(config, 'beam_width', 2),
        )

    def _extract_ascii_maze_from_prompt(self, prompt: str) -> str:
        """Extract ASCII maze representation from prompt if available"""
        lines = prompt.split('\n')
        maze_lines = []
        in_maze = False
        
        for line in lines:
            # Start of ASCII maze (contains # characters and is structured)
            if '#' in line and len(line) > 5 and line.count('#') > 2:
                in_maze = True
                maze_lines.append(line)
            elif in_maze and line.strip():
                if '#' in line or 'S' in line or 'E' in line or ' ' in line:
                    maze_lines.append(line)
                else:
                    break
            elif in_maze and not line.strip():
                break
        
        if maze_lines:
            self.search_stats["ascii_mazes_extracted"] += 1
            return '\n'.join(maze_lines)
        
        # If no ASCII maze found, generate a simple representation
        return self._generate_simple_maze_representation(prompt)
    
    def _generate_simple_maze_representation(self, prompt: str) -> str:
        """Generate a simple ASCII maze when none is found"""
        # Create a basic maze template for visualization
        simple_maze = """
###########
#S        #
#   ###   #
#   # #   #
#     #   #
#   # #   #
#   ###  E#
#         #
###########"""
        return simple_maze.strip()

    def propose_next_steps(self, maze_input: str, current_trajectory: str) -> List[str]:
        """
        Generate candidate next steps using the propose prompt.
        
        Args:
            maze_input: Original maze problem
            current_trajectory: Current partial solution
            
        Returns:
            List of candidate next steps/moves
        """
        # Update exploration stats
        self.search_stats["nodes_explored"] += 1
        
        # Check cache first
        cache_key = f"{hash(maze_input)}_{hash(current_trajectory)}"
        if self.proposal_cache is not None and cache_key in self.proposal_cache:
            self.search_stats["cache_hits"] += 1
            return self.proposal_cache[cache_key]
        
        # Extract ASCII maze representation for enhanced prompts
        ascii_maze = self._extract_ascii_maze_from_prompt(maze_input)
        
        # Import maze prompts
        import sys
        sys.path.append('/home/ganesh/eureka-ml-insights')
        from maze_prompts import maze_propose_prompt
        
        # Build enhanced prompt with ASCII maze
        if current_trajectory.strip():
            current_pos = self._extract_current_position(current_trajectory)
        else:
            current_pos = "start position"
        
        enhanced_input = f"{maze_input}\n\nMaze Layout:\n{ascii_maze}\n\nCurrent Position: {current_pos}\nCurrent Path: {current_trajectory}"
        prompt = maze_propose_prompt.format(input=enhanced_input)
        
        # Generate proposals
        response = self.model.generate({"prompt": prompt})
        raw_output = response.get("model_output", "")
        
        # Parse proposals from response
        proposals = self._parse_proposals(raw_output)
        result = proposals[:self.branching_factor]
        
        # Log this decision point to decision tree
        decision_point = {
            "step": self.search_stats["nodes_explored"],
            "type": "proposal_generation",
            "current_trajectory": current_trajectory,
            "current_position": current_pos,
            "ascii_maze": ascii_maze,
            "enhanced_prompt": prompt[:300] + "..." if len(prompt) > 300 else prompt,
            "raw_model_response": raw_output,
            "parsed_proposals": result,
            "timestamp": self._get_timestamp()
        }
        self.decision_tree.append(decision_point)
        
        # Cache result
        if self.proposal_cache is not None:
            self.proposal_cache[cache_key] = result
        
        return result

    def evaluate_state(self, maze_input: str, trajectory: str) -> float:
        """
        Evaluate the value/quality of current state using value prompt.
        
        Args:
            maze_input: Original maze problem
            trajectory: Current partial solution
            
        Returns:
            Float value between 0 and 1
        """
        # Update evaluation stats
        self.search_stats["evaluations_performed"] += 1
        
        # Check cache first
        cache_key = f"{hash(maze_input)}_{hash(trajectory)}"
        if self.evaluation_cache is not None and cache_key in self.evaluation_cache:
            self.search_stats["cache_hits"] += 1
            return self.evaluation_cache[cache_key]
        
        # Extract ASCII maze and positions
        ascii_maze = self._extract_ascii_maze_from_prompt(maze_input)
        current_pos = self._extract_current_position(trajectory)
        goal_pos = self._extract_goal_position(maze_input)
        
        # Import maze prompts
        import sys
        sys.path.append('/home/ganesh/eureka-ml-insights')  
        from maze_prompts import maze_value_prompt
        
        # Enhanced evaluation input with ASCII maze
        enhanced_input = f"{maze_input}\n\nMaze Layout:\n{ascii_maze}\n\nCurrent Position: {current_pos}\nGoal Position: {goal_pos}\nCurrent Path: {trajectory}"
        
        prompt = maze_value_prompt.format(input=enhanced_input)
        
        # Generate evaluation
        response = self.model.generate({"prompt": prompt})
        raw_evaluation = response.get("model_output", "")
        evaluation = raw_evaluation.lower()
        
        # Enhanced evaluation logic
        if "sure" in evaluation or "certain" in evaluation or "confident" in evaluation:
            result = 0.9
        elif "likely" in evaluation or "probably" in evaluation:
            result = 0.7
        elif "possible" in evaluation or "maybe" in evaluation:
            result = 0.5
        elif "unlikely" in evaluation or "doubtful" in evaluation:
            result = 0.3
        elif "impossible" in evaluation or "blocked" in evaluation:
            result = 0.1
        else:
            result = 0.4  # Default moderate value
        
        # Log this evaluation to decision tree
        evaluation_log = {
            "type": "state_evaluation",
            "trajectory": trajectory,
            "current_position": current_pos,
            "goal_position": goal_pos,
            "ascii_maze": ascii_maze,
            "evaluation_prompt": prompt[:200] + "..." if len(prompt) > 200 else prompt,
            "raw_evaluation_response": raw_evaluation,
            "numeric_value": result,
            "timestamp": self._get_timestamp()
        }
        
        # Add to latest decision point if exists, otherwise create new entry
        if self.decision_tree:
            if "evaluations" not in self.decision_tree[-1]:
                self.decision_tree[-1]["evaluations"] = []
            self.decision_tree[-1]["evaluations"].append(evaluation_log)
        else:
            self.decision_tree.append({"evaluations": [evaluation_log]})
        
        # Cache result
        if self.evaluation_cache is not None:
            self.evaluation_cache[cache_key] = result
        
        return result

    def _get_timestamp(self):
        """Get current timestamp for logging"""
        import time
        return time.time()
    
    def _save_decision_tree(self, uid: int):
        """Save the current decision tree to a file"""
        decision_tree_file = os.path.join(self.output_dir, f"decision_tree_uid_{uid}.json")
        os.makedirs(self.output_dir, exist_ok=True)
        
        tree_data = {
            "uid": uid,
            "search_stats": self.search_stats,
            "decision_tree": self.decision_tree,
            "total_nodes_explored": len(self.decision_tree),
            "search_completed_at": self._get_timestamp()
        }
        
        with open(decision_tree_file, 'w') as f:
            json.dump(tree_data, f, indent=2)
        
        return decision_tree_file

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
            
            # Early termination if we found a high-confidence solution
            if self.early_termination and best_terminal and best_value >= 0.85:
                log.info(f"Early termination at depth {depth} with confidence {best_value:.3f}")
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
                        
                        # Improved pruning with higher threshold
                        if value > 0.3:  # Increased from 0.2 for better pruning
                            new_candidates.append({
                                "trajectory": new_trajectory,
                                "value": value, 
                                "depth": depth + 1
                            })
                            
                except Exception as e:
                    log.warning(f"Error in proposal generation: {e}")
                    continue
            
            # Keep only top candidates for next iteration (reduced from branching_factor * 2)
            new_candidates.sort(key=lambda x: x["value"], reverse=True)
            candidates = new_candidates[:self.max_candidates_per_level]
            
            log.debug(f"Depth {depth}: {len(candidates)} candidates, best_value: {best_value:.3f}")
        
        # Return best result
        if best_terminal:
            return {
                "trajectory": best_terminal["trajectory"],
                "final_answer": self._extract_final_answer(best_terminal["trajectory"]),
                "search_successful": True,
                "best_value": best_terminal["value"],
                "search_depth": best_terminal["depth"],
                "search_method": "bfs"
            }
        elif candidates:
            # Return best non-terminal candidate
            best_candidate = max(candidates, key=lambda x: x["value"])
            return {
                "trajectory": best_candidate["trajectory"],
                "final_answer": self._extract_final_answer(best_candidate["trajectory"]),
                "search_successful": False,
                "best_value": best_candidate["value"],
                "search_depth": best_candidate["depth"],
                "search_method": "bfs"
            }
        else:
            return {
                "trajectory": "",
                "final_answer": "",
                "search_successful": False,
                "best_value": 0.0,
                "search_depth": 0,
                "search_method": "bfs"
            }

    def beam_search(self, maze_input: str) -> Dict[str, Any]:
        """
        Beam Search implementation of Tree of Thought.
        
        Maintains a fixed-size beam of top candidates and prunes more aggressively
        than BFS. More memory efficient for large search spaces.
        
        Args:
            maze_input: The maze problem to solve
            
        Returns:
            Dictionary with best trajectory and metadata
        """
        # Initialize beam with empty trajectory
        beam = [{"trajectory": "", "value": 0.5, "depth": 0}]
        best_terminal = None
        best_value = 0.0
        
        for depth in range(self.max_depth):
            if not beam:
                break
            
            # Early termination if we found a high-confidence solution
            if self.early_termination and best_terminal and best_value >= 0.85:
                log.info(f"Beam search early termination at depth {depth} with confidence {best_value:.3f}")
                break
                
            new_beam = []
            
            for candidate in beam:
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
                    
                    # Evaluate each proposal and add to new beam
                    for proposal in proposals:
                        new_trajectory = trajectory + "\n" + proposal if trajectory else proposal
                        value = self.evaluate_state(maze_input, new_trajectory)
                        
                        # Add all proposals to beam (will be pruned below)
                        new_beam.append({
                            "trajectory": new_trajectory,
                            "value": value, 
                            "depth": depth + 1,
                            "parent_value": candidate["value"]
                        })
                            
                except Exception as e:
                    log.warning(f"Error in beam search proposal generation: {e}")
                    continue
            
            # Beam pruning: Keep only top beam_width candidates
            # Sort by value (descending) and take top beam_width
            new_beam.sort(key=lambda x: x["value"], reverse=True)
            beam = new_beam[:self.beam_width]
            
            # Update search stats
            self.search_stats["branches_pruned"] += max(0, len(new_beam) - self.beam_width)
            
            current_best = beam[0]["value"] if beam else 0.0
            log.debug(f"Beam depth {depth}: {len(beam)} candidates in beam, best_value: {current_best:.3f}, terminal_best: {best_value:.3f}")
        
        # Return best result (prioritize terminal solutions)
        if best_terminal:
            return {
                "trajectory": best_terminal["trajectory"],
                "final_answer": self._extract_final_answer(best_terminal["trajectory"]),
                "search_successful": True,
                "best_value": best_terminal["value"],
                "search_depth": best_terminal["depth"],
                "search_method": "beam_search"
            }
        elif beam:
            # Return best candidate from final beam
            best_candidate = max(beam, key=lambda x: x["value"])
            return {
                "trajectory": best_candidate["trajectory"],
                "final_answer": self._extract_final_answer(best_candidate["trajectory"]),
                "search_successful": False,
                "best_value": best_candidate["value"],
                "search_depth": best_candidate["depth"],
                "search_method": "beam_search"
            }
        else:
            return {
                "trajectory": "",
                "final_answer": "",
                "search_successful": False,
                "best_value": 0.0,
                "search_depth": 0,
                "search_method": "beam_search"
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
                
                # Reset decision tree for this sample
                self.decision_tree = []
                self.search_stats = {
                    "nodes_explored": 0,
                    "evaluations_performed": 0,
                    "branches_pruned": 0,
                    "cache_hits": 0,
                    "ascii_mazes_extracted": 0
                }
                
                # Perform Tree of Thought search
                if self.search_method == "bfs":
                    result = self.bfs_search(maze_input)
                elif self.search_method == "beam":
                    result = self.beam_search(maze_input)
                else:
                    result = self.bfs_search(maze_input)  # Default to BFS
                
                # Save decision tree for this sample
                decision_tree_file = self._save_decision_tree(uid)
                
                # Package result with enhanced logging information
                output_record = {
                    "uid": uid,
                    "data_point_id": data_point_id, 
                    "prompt": maze_input,
                    "model_output": result["final_answer"],
                    "n_output_tokens": len(result["final_answer"].split()) if result["final_answer"] else 0,  # Add required field
                    "tot_trajectory": result["trajectory"],
                    "tot_search_successful": result["search_successful"],
                    "tot_best_value": result["best_value"],
                    "tot_search_depth": result["search_depth"],
                    "tot_method": result.get("search_method", self.search_method),
                    "search_stats": self.search_stats.copy(),
                    "decision_tree_file": decision_tree_file,
                    "ascii_maze_included": self.search_stats["ascii_mazes_extracted"] > 0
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
        # First extract the ASCII maze from the input
        ascii_maze = self._extract_ascii_maze_from_prompt(maze_input)
        if not ascii_maze:
            return "(goal)"
        
        # Look for 'E' in the clean maze representation
        lines = ascii_maze.split('\n')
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