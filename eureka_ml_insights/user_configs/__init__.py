"""Lightweight, lazy exports for user configs to avoid heavy imports at module import time.

This module exposes selected experiment config classes on-demand via __getattr__ and __dir__,
so importing eureka_ml_insights.user_configs doesn't trigger loading datasets/torch.
Add more names to _LAZY_MAP as needed.
"""

from importlib import import_module

# Map exported names to (module_path, attribute_name)
_LAZY_MAP = {
    # Steps pipelines we need for this run
    "MAZE_STEPS_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.maze_steps",
        "MAZE_STEPS_PIPELINE",
    ),
    "SPATIAL_MAP_STEPS_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.spatial_map_steps",
        "SPATIAL_MAP_STEPS_PIPELINE",
    ),
    # Common maze baseline exports (optional; add more as needed)
    "MAZE_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.maze",
        "MAZE_PIPELINE",
    ),
    "MAZE_TEXTONLY_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.maze",
        "MAZE_TEXTONLY_PIPELINE",
    ),
    "MAZE_REPORTING_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.maze",
        "MAZE_REPORTING_PIPELINE",
    ),
    "MAZE_COT_TEXTONLY_PIPELINE": (
        "eureka_ml_insights.user_configs.vision_language.maze",
        "MAZE_COT_TEXTONLY_PIPELINE",
    ),
}


def __getattr__(name: str):
    if name in _LAZY_MAP:
        module_path, attr = _LAZY_MAP[name]
        module = import_module(module_path)
        return getattr(module, attr)
    raise AttributeError(f"module 'eureka_ml_insights.user_configs' has no attribute '{name}'")


def __dir__():
    # Expose only the lazily-loadable names here
    return sorted(list(_LAZY_MAP.keys()))


__all__ = list(_LAZY_MAP.keys())
