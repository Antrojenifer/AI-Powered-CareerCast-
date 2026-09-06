"""CareerCast — AI-Powered Career Intelligence Platform."""
__version__ = "4.0.0"

from ml.predict import predict_career, get_metrics, load_metrics
from ml.skill_gap import analyze_skill_gap, build_gap_report, build_learning_roadmap

__all__ = [
    "__version__",
    "predict_career",
    "get_metrics",
    "load_metrics",
    "analyze_skill_gap",
    "build_gap_report",
    "build_learning_roadmap",
]
