"""
Maze Tree of Thought Experiment Configuration

This implements proper Tree of Thought search for maze navigation using the
princeton-nlp methodology with propose/value functions and BFS search.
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
    ComponentConfig,
)


class MAZE_TOT_SEARCH_PIPELINE(ExperimentConfig):
    """
    Pipeline for Tree of Thought search on maze navigation.
    
    This implements proper ToT methodology with:
    1. Propose function to generate candidate moves
    2. Value function to evaluate intermediate states  
    3. BFS search to explore the solution tree
    """

    def configure_pipeline(
        self, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        
        # Extract model_config from kwargs
        model_config = kwargs.get("model_config")
        if model_config is None:
            raise ValueError("model_config is required but not provided in kwargs")
        
        # Configure the data processing component with limited samples
        limit = kwargs.get("limit", 10)  # Default to 10 samples
        
        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "tasks": "maze_text_only",  # Use maze_text_only config for ASCII mazes
                    "split": "val_g10",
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
        self.tot_search_comp.max_depth = int(kwargs.get("tot_max_depth", 4))
        self.tot_search_comp.search_method = kwargs.get("tot_search_method", "beam")
        self.tot_search_comp.beam_width = int(kwargs.get("tot_beam_width", 2))
        self.tot_search_comp.early_termination = kwargs.get("tot_early_termination", True)
        self.tot_search_comp.cache_evaluations = kwargs.get("tot_cache_evaluations", True)
        self.tot_search_comp.max_candidates_per_level = int(kwargs.get("tot_max_candidates_per_level", 2))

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