"""Milestone 2 Stage 1-3 training, distillation, augmentation, and benchmarking."""
from .augmentations import (
    AugmentationConfig,
    PhysicsAugmentationPipeline,
    apply_mounting_rotation,
    apply_sensor_noise,
    apply_structured_imu_dropout,
    apply_time_speed_warp,
    apply_visual_delay_staleness,
)
from .benchmark import ProfileResult, profile_all_models, profile_module
from .dataset import Stage1FastDataset, Stage2DistillDataset, Stage3FusionDataset
from .distill import (
    OfflineTeacherFeatureCache,
    Stage2Config,
    Stage2DistillationTrainer,
    SyntheticMockTeacher,
    build_synthetic_mock_teacher_adapter,
)
from .losses import L_FM, L_KD, L_fast, L_fusion
from .train_fast import (
    Stage1Config,
    Stage1FastModel,
    Stage1Trainer,
    out_of_fold_phase_predictions,
)
from .train_fusion import (
    Stage3Config,
    Stage3FusionModel,
    Stage3FusionTrainer,
    run_head_comparison,
)

__all__ = [
    "AugmentationConfig",
    "PhysicsAugmentationPipeline",
    "apply_mounting_rotation",
    "apply_sensor_noise",
    "apply_structured_imu_dropout",
    "apply_time_speed_warp",
    "apply_visual_delay_staleness",
    "ProfileResult",
    "profile_all_models",
    "profile_module",
    "Stage1FastDataset",
    "Stage2DistillDataset",
    "Stage3FusionDataset",
    "OfflineTeacherFeatureCache",
    "Stage2Config",
    "Stage2DistillationTrainer",
    "SyntheticMockTeacher",
    "build_synthetic_mock_teacher_adapter",
    "L_FM",
    "L_KD",
    "L_fast",
    "L_fusion",
    "Stage1Config",
    "Stage1FastModel",
    "Stage1Trainer",
    "out_of_fold_phase_predictions",
    "Stage3Config",
    "Stage3FusionModel",
    "Stage3FusionTrainer",
    "run_head_comparison",
]
