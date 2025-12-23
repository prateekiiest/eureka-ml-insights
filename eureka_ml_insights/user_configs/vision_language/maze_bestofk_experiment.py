"""
Best-of-K Experiment with Oracle and LLM Critics for Maze Dataset

This module implements experiments to reproduce best-of-K performance on the Maze dataset
using two types of verifiers:
1. Oracle critic: Uses ground-truth (gt) answer as the verifier
2. LLM critic: Uses Qwen3-instruct-7B as the answer verifier without access to gt answer

Aggregation schemes:
- Best-of-K: Select the best output based on critic scores
- Majority voting: Select the most common output

Usage:
    python main.py --experiment MAZE_BESTOFK_ORACLE_PIPELINE --model_config VLLM_QWEN3_CONFIG \
        --model_name Qwen/Qwen2.5-7B-Instruct --k 5
"""

import os

from eureka_ml_insights.configs.experiment_config import ExperimentConfig
from eureka_ml_insights.core import (
    EvalReporting,
    Inference,
    PromptProcessing,
    DataProcessing,
    DataJoin,
)

from eureka_ml_insights.data_utils import (
    AddColumn,
    HFDataReader,
    DataLoader,
    MMDataLoader,
    CopyColumn,
    ExtractUsageTransform,
    ReplaceStringsTransform,
    RunPythonTransform,
    MajorityVoteTransform,
    ColumnRename,
    DataReader,
    ExtractQuestionOptions,
    ExtractAnswerSpatialMapAndMaze,
    MultiplyTransform,
    SequenceTransform,
    RegexTransform,
    SamplerTransform,
)
from eureka_ml_insights.metrics import (
    SubstringExistsMatch,
    BiLevelAggregator,
    BiLevelCountAggregator,
    CountAggregator,
)

from eureka_ml_insights.configs import (
    AggregatorConfig,
    DataProcessingConfig,
    DataSetConfig,
    EvalReportingConfig,
    InferenceConfig,
    MetricConfig,
    ModelConfig,
    PipelineConfig,
    PromptProcessingConfig,
    DataJoinConfig,
)
from eureka_ml_insights.configs.config import StepVerifierConfig
from eureka_ml_insights.core.step_verifier import StepVerifier


class MAZE_BESTOFK_ORACLE_PIPELINE(ExperimentConfig):
    """
    Pipeline for best-of-K experiment using ground-truth answer as oracle critic.
    
    This pipeline:
    1. Samples K outputs in parallel for each question
    2. Uses ground-truth answer to verify each output
    3. Aggregates results using both best-of-K and majority voting
    """

    def configure_pipeline(
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        k = int(kwargs.get("k", 5))
        
        # Configure the data processing component with K repeats for sampling
        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "split": "val_g10",
                    "tasks": "maze",
                    "transform": MultiplyTransform(n_repeats=k),
                },
            ),
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/basic.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "data_processing_output"),
        )

        # Configure the inference component to generate K outputs in parallel
        self.inference_comp = InferenceConfig(
            component_type=Inference,
            model_config=model_config,
            data_loader_config=DataSetConfig(
                MMDataLoader,
                {
                    "path": os.path.join(
                        self.data_processing_comp.output_dir, "transformed_data.jsonl"
                    ),
                    "load_images": False,  # Disable image loading for text-only models (e.g., NVIDIA API)
                },
            ),
            output_dir=os.path.join(self.log_dir, "inference_result"),
            resume_from=resume_from,
            max_concurrent=int(kwargs.get("max_concurrent", 10)),
        )

        # Optional: step verifier (lock-step synchronous) that produces one validated trajectory
        if kwargs.get("enable_step_verifier", False):
            # use the same model by default for critic as well
            critic_model_cfg = kwargs.get("eval_model_config", model_config)
            self.step_verifier_comp = StepVerifierConfig(
                component_type=StepVerifier,
                model_config=model_config,
                data_loader_config=DataSetConfig(
                    MMDataLoader,
                    {
                        "path": os.path.join(self.data_processing_comp.output_dir, "transformed_data.jsonl"),
                        "load_images": True,
                    },
                ),
                critic_model_config=critic_model_cfg,
                max_steps=int(kwargs.get("step_max_steps", 200)),
                retries_per_step=int(kwargs.get("step_retries", 3)),
                mode=kwargs.get("step_mode", "binary"),
                output_dir=os.path.join(self.log_dir, "step_verifier"),
            )

        # Post-process inference results: extract answers
        self.preeval_data_post_processing_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.inference_comp.output_dir, "inference_result.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            ExtractUsageTransform(model_config),
                            ExtractQuestionOptions(
                                prompt_column_name="prompt",
                                extracted_options_column_name="target_options_answers",
                            ),
                            ColumnRename(name_mapping={"model_output": "model_output_raw"}),
                            ExtractAnswerSpatialMapAndMaze(
                                answer_column_name="model_output_raw",
                                extracted_answer_column_name="model_output",
                                extracted_options_column_name="target_options_answers",
                            ),
                        ],
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "preeval_data_post_processing_output"),
        )

        # Oracle critic: Use ground-truth answer to evaluate each output
        self.oracle_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.preeval_data_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(SubstringExistsMatch),
            aggregator_configs=[
                # Individual pass@1 scores for each of the K samples
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "group_by": "data_repeat_id",
                        "filename_base": "Oracle_SeparateRuns_Pass1",
                        "normalize": True,
                    },
                ),
                # Average pass@1 across all K samples
                AggregatorConfig(
                    BiLevelCountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "first_groupby": "data_repeat_id",
                        "filename_base": "Oracle_AveragePass1",
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "oracle_eval_report"),
        )

        # Convert results to numeric for aggregation
        self.posteval_data_post_processing_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.oracle_evalreporting_comp.output_dir, "metric_results.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            CopyColumn(
                                column_name_src="SubstringExistsMatch_result",
                                column_name_dst="SubstringExistsMatch_result_numeric",
                            ),
                            ReplaceStringsTransform(
                                columns=["SubstringExistsMatch_result_numeric"],
                                mapping={"incorrect": "0", "correct": "1", "none": "NaN"},
                                case=False,
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "posteval_data_post_processing_output"),
        )

        # Best-of-K: Take the maximum score across K samples for each question
        self.bestofk_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.posteval_data_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                },
            ),
            aggregator_configs=[
                # Best-of-K: aggregate by data_point_id and take max
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result_numeric"],
                        "first_groupby": "data_point_id",
                        "filename_base": f"Oracle_BestOf{k}",
                        "agg_fn": "max",
                    },
                ),
                # Best-of-K grouped by task
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result_numeric"],
                        "first_groupby": "data_point_id",
                        "second_groupby": "task",
                        "filename_base": f"Oracle_BestOf{k}_GroupBy_task",
                        "agg_fn": "max",
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, f"bestof{k}_eval_report"),
        )

        # Majority Vote: Aggregate outputs by majority voting
        self.data_post_processing_mv = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.oracle_evalreporting_comp.output_dir, "metric_results.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            MajorityVoteTransform(model_output_col="model_output"),
                            ColumnRename(
                                name_mapping={
                                    "model_output": "model_output_onerun",
                                    "majority_vote": "model_output",
                                }
                            ),
                            RunPythonTransform(
                                "df = df[df['data_repeat_id'] == 'repeat_0']"
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "data_post_processing_mv"),
        )

        # Evaluate majority vote results
        self.mv_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.data_post_processing_mv.output_dir, "transformed_data.jsonl"
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(SubstringExistsMatch),
            aggregator_configs=[
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "filename_base": f"Oracle_MajorityVote_K{k}",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "group_by": ["task"],
                        "filename_base": f"Oracle_MajorityVote_K{k}_GroupBy_task",
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "majorityvote_eval_report"),
        )

        # Configure the pipeline
        component_list = [
            self.data_processing_comp,
            self.inference_comp,
        ]
        if kwargs.get("enable_step_verifier", False) and hasattr(self, "step_verifier_comp"):
            component_list.append(self.step_verifier_comp)
        component_list.extend(
            [
                self.preeval_data_post_processing_comp,
                self.oracle_evalreporting_comp,
                self.posteval_data_post_processing_comp,
                self.bestofk_evalreporting_comp,
                self.data_post_processing_mv,
                self.mv_evalreporting_comp,
            ]
        )

        return PipelineConfig(component_list, self.log_dir)


class MAZE_BESTOFK_LLM_CRITIC_PIPELINE(ExperimentConfig):
    """
    Pipeline for best-of-K experiment using LLM as critic (no access to ground truth).
    
    This pipeline:
    1. Samples K outputs in parallel for each question
    2. Uses an LLM (Qwen3-instruct-7B) to verify each output
    3. Aggregates results using both best-of-K and majority voting
    """

    def configure_pipeline(
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        k = int(kwargs.get("k", 5))
        critic_model_config = kwargs.get("eval_model_config", model_config)
        
        # Configure the data processing component with K repeats for sampling
        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "split": "val_g10",
                    "tasks": "maze",
                    "transform": MultiplyTransform(n_repeats=k),
                },
            ),
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/basic.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "data_processing_output"),
        )

        # Configure the inference component to generate K outputs in parallel
        self.inference_comp = InferenceConfig(
            component_type=Inference,
            model_config=model_config,
            data_loader_config=DataSetConfig(
                MMDataLoader,
                {
                    "path": os.path.join(
                        self.data_processing_comp.output_dir, "transformed_data.jsonl"
                    ),
                    "load_images": False,  # Disable image loading for text-only models (e.g., NVIDIA API)
                },
            ),
            output_dir=os.path.join(self.log_dir, "inference_result"),
            resume_from=resume_from,
            max_concurrent=int(kwargs.get("max_concurrent", 10)),
        )

        # Post-process inference results: extract answers
        self.preeval_data_post_processing_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.inference_comp.output_dir, "inference_result.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            ExtractUsageTransform(model_config),
                            ExtractQuestionOptions(
                                prompt_column_name="prompt",
                                extracted_options_column_name="target_options_answers",
                            ),
                            ColumnRename(name_mapping={"model_output": "model_output_raw"}),
                            ExtractAnswerSpatialMapAndMaze(
                                answer_column_name="model_output_raw",
                                extracted_answer_column_name="model_output",
                                extracted_options_column_name="target_options_answers",
                            ),
                        ],
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "preeval_data_post_processing_output"),
        )

        # Prepare prompts for LLM critic to verify answers
        self.critic_prompt_processing = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.preeval_data_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            # Store original prompt and model output
                            ColumnRename(
                                name_mapping={
                                    "prompt": "original_prompt",
                                    "model_output": "candidate_answer",
                                }
                            ),
                            AddColumn(column_name="prompt"),
                        ]
                    ),
                },
            ),
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/maze_critic.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "critic_prompt_processing"),
        )

        # LLM critic: Use LLM to verify each candidate answer
        self.critic_inference_comp = InferenceConfig(
            component_type=Inference,
            model_config=critic_model_config,
            data_loader_config=DataSetConfig(
                MMDataLoader,
                {
                    "path": os.path.join(
                        self.critic_prompt_processing.output_dir, "transformed_data.jsonl"
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "critic_inference_result"),
            max_concurrent=int(kwargs.get("max_concurrent", 10)),
        )

        # Parse critic responses and extract verification scores
        self.critic_post_processing_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.critic_inference_comp.output_dir, "inference_result.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            # Restore candidate_answer to model_output
                            ColumnRename(
                                name_mapping={
                                    "model_output": "critic_response",
                                    "candidate_answer": "model_output",
                                }
                            ),
                            # Extract verification result from critic response
                            # Assume critic responds with "correct" or "incorrect"
                            RunPythonTransform(
                                """
import re
def extract_critic_score(critic_response):
    if not critic_response or not isinstance(critic_response, str):
        return 0
    critic_lower = critic_response.lower()
    # Look for explicit correct/incorrect statements
    if 'correct' in critic_lower and 'incorrect' not in critic_lower:
        return 1
    elif 'incorrect' in critic_lower:
        return 0
    # Look for yes/no responses
    elif 'yes' in critic_lower and 'no' not in critic_lower:
        return 1
    elif 'no' in critic_lower:
        return 0
    # Default to 0 if unclear
    return 0

df['critic_score'] = df['critic_response'].apply(extract_critic_score)
"""
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "critic_post_processing"),
        )

        # Best-of-K using LLM critic scores
        self.bestofk_critic_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.critic_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                },
            ),
            aggregator_configs=[
                # Best-of-K using critic scores: aggregate by data_point_id and take max
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["critic_score"],
                        "first_groupby": "data_point_id",
                        "filename_base": f"LLMCritic_BestOf{k}_CriticScore",
                        "agg_fn": "max",
                    },
                ),
                # Average critic score across all K samples
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["critic_score"],
                        "first_groupby": "data_repeat_id",
                        "filename_base": f"LLMCritic_AverageCriticScore",
                        "agg_fn": "mean",
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, f"bestof{k}_critic_eval_report"),
        )

        # Now evaluate against ground truth to get actual accuracy
        # Select best answer per question based on critic score
        self.select_best_answer = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.critic_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            # For each data_point_id, select the answer with highest critic score
                            RunPythonTransform(
                                """
# Sort by critic_score descending and take first per data_point_id
df = df.sort_values('critic_score', ascending=False)
df = df.groupby('data_point_id').first().reset_index()
"""
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "select_best_answer"),
        )

        # Evaluate selected answers against ground truth
        self.gt_eval_bestofk_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.select_best_answer.output_dir, "transformed_data.jsonl"
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(SubstringExistsMatch),
            aggregator_configs=[
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "filename_base": f"LLMCritic_BestOf{k}_GroundTruthAccuracy",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "group_by": ["task"],
                        "filename_base": f"LLMCritic_BestOf{k}_GroundTruthAccuracy_GroupBy_task",
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "gt_eval_bestofk"),
        )

        # Majority Vote on candidate answers
        self.data_post_processing_mv = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.critic_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            MajorityVoteTransform(model_output_col="model_output"),
                            ColumnRename(
                                name_mapping={
                                    "model_output": "model_output_onerun",
                                    "majority_vote": "model_output",
                                }
                            ),
                            RunPythonTransform(
                                "df = df[df['data_repeat_id'] == 'repeat_0']"
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "data_post_processing_mv"),
        )

        # Evaluate majority vote results against ground truth
        self.mv_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.data_post_processing_mv.output_dir, "transformed_data.jsonl"
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(SubstringExistsMatch),
            aggregator_configs=[
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "filename_base": f"LLMCritic_MajorityVote_K{k}",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "group_by": ["task"],
                        "filename_base": f"LLMCritic_MajorityVote_K{k}_GroupBy_task",
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "majorityvote_eval_report"),
        )

        # Configure the pipeline
        component_list = [
            self.data_processing_comp,
            self.inference_comp,
        ]
        if kwargs.get("enable_step_verifier", False) and hasattr(self, "step_verifier_comp"):
            component_list.append(self.step_verifier_comp)
        component_list.extend(
            [
                self.preeval_data_post_processing_comp,
                self.critic_prompt_processing,
                self.critic_inference_comp,
                self.critic_post_processing_comp,
                self.bestofk_critic_evalreporting_comp,
                self.select_best_answer,
                self.gt_eval_bestofk_comp,
                self.data_post_processing_mv,
                self.mv_evalreporting_comp,
            ]
        )

        return PipelineConfig(component_list, self.log_dir)


class MAZE_BESTOFK_ORACLE_TOT_PIPELINE(MAZE_BESTOFK_ORACLE_PIPELINE):
    """
    Pipeline for best-of-K experiment using Tree of Thought prompting with oracle critic.
    
    This extends MAZE_BESTOFK_ORACLE_PIPELINE to use ToT reasoning strategy.
    """

    def configure_pipeline(
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        # Override prompt template with ToT
        self.data_processing_comp.prompt_template_path = os.path.join(
            os.path.dirname(__file__),
            "../../prompt_templates/vision_language_templates/tot.jinja",
        )
        return config


class MAZE_BESTOFK_LLM_CRITIC_TOT_PIPELINE(MAZE_BESTOFK_LLM_CRITIC_PIPELINE):
    """
    Pipeline for best-of-K experiment using Tree of Thought prompting with LLM critic.
    
    This extends MAZE_BESTOFK_LLM_CRITIC_PIPELINE to use ToT reasoning strategy.
    """

    def configure_pipeline(
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        config = super().configure_pipeline(model_config, resume_from, **kwargs)
        # Override prompt template with ToT
        self.data_processing_comp.prompt_template_path = os.path.join(
            os.path.dirname(__file__),
            "../../prompt_templates/vision_language_templates/tot.jinja",
        )
        return config


class MAZE_TOT_SEARCH_PIPELINE(ExperimentConfig):
    """
    Pipeline for Tree of Thought search on maze navigation.
    
    This implements proper ToT methodology with:
    1. Propose function to generate candidate moves
    2. Value function to evaluate intermediate states  
    3. BFS search to explore the solution tree
    """

    def configure_pipeline(
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        
        # Configure the data processing component with limited samples
        limit = kwargs.get("limit", 10)  # Default to 10 samples
        
        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "split": "val_g10",
                    "tasks": "maze",
                    "transform": SamplerTransform(sample_count=limit, random_seed=42),
                },
            ),
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/basic.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "data_processing_output"),
        )

        # Configure Tree of Thought search component  
        from eureka_ml_insights.core.tot_search import ToTSearchComponent
        
        self.tot_search_comp = InferenceConfig(
            component_type=ToTSearchComponent,
            model_config=model_config,
            data_loader_config=DataSetConfig(
                MMDataLoader,
                {
                    "path": os.path.join(
                        self.data_processing_comp.output_dir, "transformed_data.jsonl"
                    ),
                    "load_images": False,
                },
            ),
            output_dir=os.path.join(self.log_dir, "tot_search_output"),
        )
        
        # Store ToT parameters as config attributes - optimized defaults
        self.tot_search_comp.branching_factor = int(kwargs.get("tot_branching_factor", 2))
        self.tot_search_comp.max_depth = int(kwargs.get("tot_max_depth", 6))
        self.tot_search_comp.search_method = kwargs.get("tot_search_method", "bfs")
        self.tot_search_comp.early_termination = kwargs.get("tot_early_termination", True)
        self.tot_search_comp.cache_evaluations = kwargs.get("tot_cache_evaluations", True)
        self.tot_search_comp.max_candidates_per_level = int(kwargs.get("tot_max_candidates_per_level", 3))

        # Post-process ToT search results: extract answers  
        self.preeval_data_post_processing_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.tot_search_comp.output_dir, "tot_search_results.jsonl"
                    ),
                    "format": ".jsonl",
                    "transform": SequenceTransform(
                        [
                            ExtractUsageTransform(model_config),
                            ExtractQuestionOptions(
                                prompt_column_name="prompt",
                                extracted_options_column_name="target_options_answers",
                            ),
                            ColumnRename(name_mapping={"model_output": "model_output_raw"}),
                            ExtractAnswerSpatialMapAndMaze(
                                answer_column_name="model_output_raw",
                                extracted_answer_column_name="model_output",
                                extracted_options_column_name="target_options_answers",
                            ),
                        ],
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "preeval_data_post_processing_output"),
        )

        # Evaluate ToT search results against ground truth
        self.tot_evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.preeval_data_post_processing_comp.output_dir,
                        "transformed_data.jsonl",
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(SubstringExistsMatch),
            aggregator_configs=[
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "filename_base": "ToTSearch_Accuracy",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["SubstringExistsMatch_result"],
                        "group_by": ["task"],
                        "filename_base": "ToTSearch_Accuracy_GroupBy_task", 
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "tot_eval_report"),
        )

        # Configure the pipeline
        component_list = [
            self.data_processing_comp,
            self.tot_search_comp,
            self.preeval_data_post_processing_comp,
            self.tot_evalreporting_comp,
        ]

        return PipelineConfig(component_list, self.log_dir)
