"""Package initializer for eureka_ml_insights.

Intentionally left minimal. The previous quick test script attempted
`from eureka_ml_insights import main` which failed because `main.py`
is a top-level script, not a module re-exported here. To run the
pipeline programmatically, import `eureka_ml_insights.core.Pipeline`
and the desired user config classes from
`eureka_ml_insights.user_configs` instead of pulling in `main`.
"""

__all__ = []

