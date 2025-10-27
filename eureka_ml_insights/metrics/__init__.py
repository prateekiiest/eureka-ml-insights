"""Lightweight metrics package init.

Import metrics directly from their submodules to avoid importing heavy dependencies at package import:
- from eureka_ml_insights.metrics.metrics_base import IdentityMetric, SubstringExistsMatch, Metric
- from eureka_ml_insights.metrics.reports import Reporter, CountAggregator, BiLevelAggregator, ...
"""

__all__ = []
