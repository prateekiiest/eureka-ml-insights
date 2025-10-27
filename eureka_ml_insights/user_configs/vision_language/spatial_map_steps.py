"""SPATIAL_MAP steps pipeline: slash-delimited steps with per-slash simple verification."""

import os

from eureka_ml_insights.configs.experiment_config import ExperimentConfig
from eureka_ml_insights.core import (
    DataProcessing,
    EvalReporting,
    Inference,
    PromptProcessing,
)

from eureka_ml_insights.data_utils import (
    DataReader,
    HFDataReader,
    MMDataLoader,
    MultiplyTransform,
    SequenceTransform,
    ExtractUsageTransform,
)
from eureka_ml_insights.data_utils.transform import SlashStepVerifierTransform
from eureka_ml_insights.metrics import (
    BiLevelAggregator,
    BiLevelCountAggregator,
    CountAggregator,
    IdentityMetric,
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
)


class SPATIAL_MAP_STEPS_PIPELINE(ExperimentConfig):  # noqa: N801
    """Pipeline for SPATIAL_MAP using slash steps + simple verifier; best-of-N via repeats."""

    def configure_pipeline(  # type: ignore[override]
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        n_repeats = int(kwargs.get("n_repeats", 5))

        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=DataSetConfig(
                HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "split": "val_noinstruction",
                    "tasks": "spatial_map",
                    "transform": MultiplyTransform(n_repeats=n_repeats),
                },
            ),
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/steps.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "data_processing_output"),
        )

        self.inference_comp = InferenceConfig(
            component_type=Inference,
            model_config=model_config,
            data_loader_config=DataSetConfig(
                MMDataLoader,
                {
                    "path": os.path.join(
                        self.data_processing_comp.output_dir, "transformed_data.jsonl"
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "inference_result"),
            resume_from=resume_from,
            max_concurrent=int(kwargs.get("max_concurrent", 4)),
        )

        self.verifier_comp = DataProcessingConfig(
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
                            SlashStepVerifierTransform(
                                model_output_col="model_output",
                                target_col="ground_truth",
                                is_valid_col="is_valid",
                                step_delimiter="/",
                                trace_col="verification_trace",
                                result_col="verification_result",
                            ),
                        ]
                    ),
                },
            ),
            output_dir=os.path.join(self.log_dir, "verified_output"),
        )

        self.evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.verifier_comp.output_dir, "transformed_data.jsonl"
                    ),
                    "format": ".jsonl",
                },
            ),
            metric_config=MetricConfig(IdentityMetric),
            aggregator_configs=[
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["verification_result"],
                        "group_by": "data_repeat_id",
                        "filename_base": "Verification_SeparateRuns",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    CountAggregator,
                    {
                        "column_names": ["verification_result"],
                        "group_by": ["data_repeat_id", "task"],
                        "filename_base": "Verification_GroupBy_task_SeparateRuns",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    BiLevelCountAggregator,
                    {
                        "column_names": ["verification_result"],
                        "first_groupby": "data_repeat_id",
                        "filename_base": "Verification_AllRuns",
                        "normalize": True,
                    },
                ),
                AggregatorConfig(
                    BiLevelCountAggregator,
                    {
                        "column_names": ["verification_result"],
                        "first_groupby": ["data_repeat_id", "task"],
                        "second_groupby": "task",
                        "filename_base": "Verification_GroupBy_task_AllRuns",
                        "normalize": True,
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "eval_report"),
        )

        self.best_of_n_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                DataReader,
                {
                    "path": os.path.join(
                        self.verifier_comp.output_dir, "transformed_data.jsonl"
                    ),
                    "format": ".jsonl",
                },
            ),
            aggregator_configs=[
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["verification_result"],
                        "first_groupby": "data_point_id",
                        "filename_base": "Verification_BestOfN",
                        "agg_fn": "max",
                    },
                ),
                AggregatorConfig(
                    BiLevelAggregator,
                    {
                        "column_names": ["usage_completion"],
                        "first_groupby": "data_point_id",
                        "filename_base": "UsageCompletion_BestOfN",
                        "agg_fn": "sum",
                    },
                ),
            ],
            output_dir=os.path.join(self.log_dir, "bestofn_eval_report"),
        )

        return PipelineConfig(
            [
                self.data_processing_comp,
                self.inference_comp,
                self.verifier_comp,
                self.evalreporting_comp,
                self.best_of_n_comp,
            ],
            self.log_dir,
        )
