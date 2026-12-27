"""Các thành phần giao diện dùng chung cho ứng dụng Streamlit."""

from .charts import (
    plot_ablation_study,
    plot_class_distribution,
    plot_confusion_heatmap,
    plot_confusion_top_pairs,
    plot_cv_stage1_ig,
    plot_cv_stage2_tuning,
    plot_feature_block_breakdown,
    plot_feature_importance_by_block,
    plot_ig_distribution_by_block,
    plot_model_comparison,
    plot_per_class_extremes,
    plot_preprocessing_status,
    plot_reliability_diagram,
    plot_top_features_importance,
    plot_top_k_predictions,
)
from .image_cropper import CropSelection, draw_bbox_overlay, render_image_cropper

__all__ = [
    "CropSelection",
    "draw_bbox_overlay",
    "render_image_cropper",
    "plot_top_k_predictions",
    "plot_reliability_diagram",
    "plot_class_distribution",
    "plot_preprocessing_status",
    "plot_feature_block_breakdown",
    "plot_ig_distribution_by_block",
    "plot_cv_stage1_ig",
    "plot_cv_stage2_tuning",
    "plot_feature_importance_by_block",
    "plot_top_features_importance",
    "plot_model_comparison",
    "plot_ablation_study",
    "plot_confusion_top_pairs",
    "plot_confusion_heatmap",
    "plot_per_class_extremes",
]
