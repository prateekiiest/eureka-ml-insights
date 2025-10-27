"""MAZE steps pipeline: 1-shot best-of-N with slash-delimited steps and per-slash verification."""

import os

from eureka_ml_insights.configs.experiment_config import ExperimentConfig
from eureka_ml_insights.core import (
    DataProcessing,
    EvalReporting,
    Inference,
    PromptProcessing,
)

from eureka_ml_insights.data_utils.transform import (
    MultiplyTransform,
    SequenceTransform,
    ExtractUsageTransform,
)
from eureka_ml_insights.data_utils.json_io import SimpleJsonReader, SimpleDataLoader
from eureka_ml_insights.data_utils.transform import SlashStepVerifierTransform
from eureka_ml_insights.metrics.reports import (
    BiLevelAggregator,
    BiLevelCountAggregator,
    CountAggregator,
)
from eureka_ml_insights.metrics.metrics_base import IdentityMetric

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


class MAZE_STEPS_PIPELINE(ExperimentConfig):  # noqa: N801
    """Pipeline for MAZE using slash steps + simple verifier; best-of-N via repeats."""

    def configure_pipeline(  # type: ignore[override]
        self, model_config: ModelConfig, resume_from: str = None, **kwargs
    ) -> PipelineConfig:
        n_repeats = int(kwargs.get("n_repeats", 5))

        # 1-shot steps prompt
        use_local_sample = str(kwargs.get("use_local_sample", "false")).lower() in {"1", "true", "yes"}
        if use_local_sample:
            # Minimal local sample to avoid HuggingFace datasets/torch imports (smoke test)
            reader = DataSetConfig(
                SimpleJsonReader,
                {
                    "path": os.path.join(
                        os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                        "..",
                        "sample_data",
                        "maze_steps_sample.jsonl",
                    ),
                    "transform": MultiplyTransform(n_repeats=n_repeats),
                },
            )
        else:
            # Lazy import to avoid importing datasets when not needed
            from eureka_ml_insights.data_utils.data import HFDataReader as _HFDataReader
            reader = DataSetConfig(
                _HFDataReader,
                {
                    "path": "microsoft/VISION_LANGUAGE",
                    "split": "val_g10",
                    "tasks": "maze",
                    "transform": MultiplyTransform(n_repeats=n_repeats),
                },
            )

        self.data_processing_comp = PromptProcessingConfig(
            component_type=PromptProcessing,
            data_reader_config=reader,
            prompt_template_path=os.path.join(
                os.path.dirname(__file__),
                "../../prompt_templates/vision_language_templates/steps.jinja",
            ),
            output_dir=os.path.join(self.log_dir, "data_processing_output"),
        )

        # inference
        self.inference_comp = InferenceConfig(
            component_type=Inference,
            model_config=model_config,
            data_loader_config=DataSetConfig(
                SimpleDataLoader if use_local_sample else __import__(
                    "eureka_ml_insights.data_utils.data", fromlist=["MMDataLoader"]
                ).MMDataLoader,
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

        # Verify after each slash and record pass/fail trace
        self.verifier_comp = DataProcessingConfig(
            component_type=DataProcessing,
            data_reader_config=DataSetConfig(
                SimpleJsonReader,
                {
                    "path": os.path.join(
                        self.inference_comp.output_dir, "inference_result.jsonl"
                    ),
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

        # Reporting
        # Treat 'verification_result' as the primary signal; IdentityMetric persists rows.
        aggregators = [
            # Per-repeat accuracy (pass@1 per repeat)
            AggregatorConfig(
                CountAggregator,
                {
                    "column_names": ["verification_result"],
                    "group_by": "data_repeat_id",
                    "filename_base": "Verification_SeparateRuns",
                    "normalize": True,
                },
            ),
            # Average/std across repeats (average of N pass@1 scores)
            AggregatorConfig(
                BiLevelCountAggregator,
                {
                    "column_names": ["verification_result"],
                    "first_groupby": "data_repeat_id",
                    "filename_base": "Verification_AllRuns",
                    "normalize": True,
                },
            ),
        ]
        if not use_local_sample:
            aggregators.extend(
                [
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
                            "first_groupby": ["data_repeat_id", "task"],
                            "second_groupby": "task",
                            "filename_base": "Verification_GroupBy_task_AllRuns",
                            "normalize": True,
                        },
                    ),
                ]
            )

        self.evalreporting_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                SimpleJsonReader,
                {
                    "path": os.path.join(
                        self.verifier_comp.output_dir, "transformed_data.jsonl"
                    ),
                },
            ),
            metric_config=MetricConfig(IdentityMetric),
            aggregator_configs=aggregators if not use_local_sample else [],
            output_dir=os.path.join(self.log_dir, "eval_report"),
        )

        # Best-of-N aggregation: take max over repeats per data_point_id
        self.best_of_n_comp = EvalReportingConfig(
            component_type=EvalReporting,
            data_reader_config=DataSetConfig(
                SimpleJsonReader,
                {
                    "path": os.path.join(
                        self.verifier_comp.output_dir, "transformed_data.jsonl"
                    ),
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

        components = [
            self.data_processing_comp,
            self.inference_comp,
            self.verifier_comp,
            self.evalreporting_comp,
        ]
        if not use_local_sample:
            components.append(self.best_of_n_comp)

        return PipelineConfig(components, self.log_dir)
