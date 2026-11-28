"""Detection metrics and reproducible benchmark entry points."""
from .metrics import compute_window_metrics, compute_frame_localization_metrics, evaluate_explanation_consistency
from .benchmark_runner import ensure_labeled_evaluation_windows, run_single_dataset_benchmark, run_lovo_unseen_vehicle_benchmark

__all__ = ["compute_window_metrics", "compute_frame_localization_metrics", "evaluate_explanation_consistency",
           "ensure_labeled_evaluation_windows", "run_single_dataset_benchmark", "run_lovo_unseen_vehicle_benchmark"]
