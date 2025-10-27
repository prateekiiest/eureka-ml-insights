"""Lightweight data_utils package init to avoid heavy optional imports at module import time.

Import submodules directly, e.g.:
- from eureka_ml_insights.data_utils.prompt_processing import JinjaPromptTemplate
- from eureka_ml_insights.data_utils.transform import MultiplyTransform
- from eureka_ml_insights.data_utils.encoders import NumpyEncoder

This file intentionally does not import data_utils.data (which pulls in datasets/torch).
"""

__all__ = []
