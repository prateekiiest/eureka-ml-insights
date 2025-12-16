"""
Simple runner script for Best-of-K experiments on Maze dataset

This script provides an easy interface to run experiments with different configurations.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_oracle_experiment(k, model_name, model_config, log_dir, max_concurrent=10):
    """Run oracle critic experiment with specified K value."""
    print(f"\n{'='*80}")
    print(f"Running Oracle Critic Experiment with K={k}")
    print(f"{'='*80}\n")
    
    cmd = [
        "python", "main.py",
        "--exp_config", "MAZE_BESTOFK_ORACLE_PIPELINE",
        "--model_config", model_config,
        "--model_name", model_name,
        "--exp_logdir", str(log_dir),
        "--k", str(k),
        "--max_concurrent", str(max_concurrent),
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ Oracle K={k} experiment completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Oracle K={k} experiment failed with error: {e}")
        return False


def run_llm_critic_experiment(k, model_name, model_config, critic_model_config, 
                                log_dir, max_concurrent=10):
    """Run LLM critic experiment with specified K value."""
    print(f"\n{'='*80}")
    print(f"Running LLM Critic Experiment with K={k}")
    print(f"{'='*80}\n")
    
    cmd = [
        "python", "main.py",
        "--exp_config", "MAZE_BESTOFK_LLM_CRITIC_PIPELINE",
        "--model_config", model_config,
        "--model_name", model_name,
        "--eval_model_config", critic_model_config,
        "--exp_logdir", str(log_dir),
        "--k", str(k),
        "--max_concurrent", str(max_concurrent),
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"\n✓ LLM Critic K={k} experiment completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ LLM Critic K={k} experiment failed with error: {e}")
        return False


def generate_summary_report(results_dir):
    """Generate summary report from experiment results."""
    print(f"\n{'='*80}")
    print("Generating Summary Report")
    print(f"{'='*80}\n")
    
    import json
    import pandas as pd
    
    results_path = Path(results_dir)
    summary_data = []
    
    # Find all experiment directories
    oracle_dirs = sorted(results_path.glob("oracle_k*"))
    llm_dirs = sorted(results_path.glob("llm_critic_k*"))
    
    # Process oracle experiments
    for oracle_dir in oracle_dirs:
        k = int(oracle_dir.name.split('_k')[1])
        
        # Pass@1
        pass1_file = oracle_dir / "oracle_eval_report" / "Oracle_AveragePass1.json"
        if pass1_file.exists():
            with open(pass1_file, 'r') as f:
                pass1_data = json.load(f)
                pass1_acc = pass1_data.get('mean', 0)
                pass1_std = pass1_data.get('std', 0)
        else:
            pass1_acc, pass1_std = 0, 0
        
        # Best-of-K
        bestofk_file = oracle_dir / f"bestof{k}_eval_report" / f"Oracle_BestOf{k}.json"
        if bestofk_file.exists():
            with open(bestofk_file, 'r') as f:
                bestofk_data = json.load(f)
                bestofk_acc = bestofk_data.get('mean', 0)
        else:
            bestofk_acc = 0
        
        # Majority Vote
        mv_file = oracle_dir / "majorityvote_eval_report" / f"Oracle_MajorityVote_K{k}.json"
        if mv_file.exists():
            with open(mv_file, 'r') as f:
                mv_data = json.load(f)
                if 'correct' in mv_data and 'total' in mv_data:
                    mv_acc = mv_data['correct'] / max(mv_data['total'], 1)
                else:
                    mv_acc = mv_data.get('mean', 0)
        else:
            mv_acc = 0
        
        summary_data.append({
            'Verifier': 'Oracle (GT)',
            'K': k,
            'Pass@1 Mean': f"{pass1_acc:.4f}",
            'Pass@1 Std': f"{pass1_std:.4f}",
            'Best-of-K': f"{bestofk_acc:.4f}",
            'Majority Vote': f"{mv_acc:.4f}"
        })
    
    # Process LLM critic experiments
    for llm_dir in llm_dirs:
        k = int(llm_dir.name.split('_k')[1])
        
        # Average critic score
        avg_critic_file = llm_dir / f"bestof{k}_critic_eval_report" / "LLMCritic_AverageCriticScore.json"
        if avg_critic_file.exists():
            with open(avg_critic_file, 'r') as f:
                avg_critic_data = json.load(f)
                avg_critic_score = avg_critic_data.get('mean', 0)
        else:
            avg_critic_score = 0
        
        # Best-of-K (ground truth accuracy)
        bestofk_file = llm_dir / "gt_eval_bestofk" / f"LLMCritic_BestOf{k}_GroundTruthAccuracy.json"
        if bestofk_file.exists():
            with open(bestofk_file, 'r') as f:
                bestofk_data = json.load(f)
                if 'correct' in bestofk_data and 'total' in bestofk_data:
                    bestofk_acc = bestofk_data['correct'] / max(bestofk_data['total'], 1)
                else:
                    bestofk_acc = bestofk_data.get('mean', 0)
        else:
            bestofk_acc = 0
        
        # Majority Vote
        mv_file = llm_dir / "majorityvote_eval_report" / f"LLMCritic_MajorityVote_K{k}.json"
        if mv_file.exists():
            with open(mv_file, 'r') as f:
                mv_data = json.load(f)
                if 'correct' in mv_data and 'total' in mv_data:
                    mv_acc = mv_data['correct'] / max(mv_data['total'], 1)
                else:
                    mv_acc = mv_data.get('mean', 0)
        else:
            mv_acc = 0
        
        summary_data.append({
            'Verifier': 'LLM (Qwen3)',
            'K': k,
            'Pass@1 Mean': f"{avg_critic_score:.4f}",
            'Pass@1 Std': 'N/A',
            'Best-of-K': f"{bestofk_acc:.4f}",
            'Majority Vote': f"{mv_acc:.4f}"
        })
    
    if not summary_data:
        print("⚠ No experiment results found!")
        return
    
    # Create and save summary
    df = pd.DataFrame(summary_data)
    summary_file = results_path / "experiment_summary.csv"
    df.to_csv(summary_file, index=False)
    
    print("\n" + "="*80)
    print("EXPERIMENT SUMMARY - Best-of-K on Maze Dataset")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80)
    print(f"\n✓ Summary saved to: {summary_file}\n")
    
    # Print interpretation
    print("Metric Definitions:")
    print("  • Pass@1: Average accuracy across K independent samples")
    print("  • Best-of-K: Accuracy when selecting best answer from K samples")
    print("  • Majority Vote: Accuracy using majority voting across K samples")
    print("="*80)


def main():
    parser = argparse.ArgumentParser(
        description="Run Best-of-K experiments on Maze dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run oracle experiment with K=5
  python run_experiment.py --mode oracle --k 5

  # Run LLM critic experiment with K=3
  python run_experiment.py --mode llm-critic --k 3

  # Run all experiments with K=1,3,5
  python run_experiment.py --mode all --k-values 1 3 5

  # Generate summary from existing results
  python run_experiment.py --mode summary --results-dir ./experiment_results/maze_bestofk
        """
    )
    
    parser.add_argument(
        "--mode",
        choices=["oracle", "llm-critic", "all", "summary"],
        required=True,
        help="Experiment mode to run"
    )
    parser.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of samples (K value) for single experiment (default: 5)"
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[1, 3, 5],
        help="K values for 'all' mode (default: 1 3 5)"
    )
    parser.add_argument(
        "--model-name",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model name/path (default: Qwen/Qwen2.5-7B-Instruct)"
    )
    parser.add_argument(
        "--model-config",
        default="VLLM_QWEN3_CONFIG",
        help="Model config name (default: VLLM_QWEN3_CONFIG)"
    )
    parser.add_argument(
        "--critic-model-config",
        default=None,
        help="Critic model config (default: same as model-config)"
    )
    parser.add_argument(
        "--results-dir",
        default="./experiment_results/maze_bestofk",
        help="Directory to save results (default: ./experiment_results/maze_bestofk)"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=10,
        help="Maximum concurrent inference requests (default: 10)"
    )
    
    args = parser.parse_args()
    
    # Set critic model config to model config if not specified
    if args.critic_model_config is None:
        args.critic_model_config = args.model_config
    
    results_path = Path(args.results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    
    print(f"\n{'='*80}")
    print("Best-of-K Experiment Runner")
    print(f"{'='*80}")
    print(f"Mode: {args.mode}")
    print(f"Model: {args.model_name}")
    print(f"Model Config: {args.model_config}")
    print(f"Results Directory: {results_path}")
    print(f"{'='*80}\n")
    
    success_count = 0
    total_count = 0
    
    if args.mode == "oracle":
        log_dir = results_path / f"oracle_k{args.k}"
        total_count = 1
        if run_oracle_experiment(args.k, args.model_name, args.model_config, 
                                  log_dir, args.max_concurrent):
            success_count += 1
    
    elif args.mode == "llm-critic":
        log_dir = results_path / f"llm_critic_k{args.k}"
        total_count = 1
        if run_llm_critic_experiment(args.k, args.model_name, args.model_config,
                                      args.critic_model_config, log_dir, 
                                      args.max_concurrent):
            success_count += 1
    
    elif args.mode == "all":
        # Run oracle experiments
        for k in args.k_values:
            log_dir = results_path / f"oracle_k{k}"
            total_count += 1
            if run_oracle_experiment(k, args.model_name, args.model_config,
                                      log_dir, args.max_concurrent):
                success_count += 1
        
        # Run LLM critic experiments
        for k in args.k_values:
            log_dir = results_path / f"llm_critic_k{k}"
            total_count += 1
            if run_llm_critic_experiment(k, args.model_name, args.model_config,
                                          args.critic_model_config, log_dir,
                                          args.max_concurrent):
                success_count += 1
    
    elif args.mode == "summary":
        generate_summary_report(results_path)
        return
    
    # Generate summary if experiments were run
    if total_count > 0:
        print(f"\n{'='*80}")
        print(f"Experiment Status: {success_count}/{total_count} completed successfully")
        print(f"{'='*80}\n")
        
        if success_count > 0:
            generate_summary_report(results_path)


if __name__ == "__main__":
    model_name = 'Qwen3-instruct-7B'  # Specify the model name
    main()
