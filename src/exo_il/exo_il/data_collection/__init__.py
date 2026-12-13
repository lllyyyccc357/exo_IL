"""Offline-safe multimodal acquisition, FSR annotation and dataset export.

Run from a shell with src/exo_il on PYTHONPATH::

    python -m exo_il.data_collection record --source mock --with-rokid \
        --subject s1 --stair stairs1 --trial-id trial1 \
        --scenario left_lead_stair --duration-s 3.2 --out-dir /tmp/trials
    python -m exo_il.data_collection validate --dataset-root /tmp/trials
    python -m exo_il.data_collection export --dataset-root /tmp/trials \
        --out-manifest /tmp/training.json

Export requires at least three independent subject/stair/trial components.
Use globally unique trial IDs for Stage 2 cache identities. Each manifest
entry resolves relative to dataset_root; load_recorded_trial returns a trial
accepted directly by all three existing training Dataset classes.

Hardware: source the Jazzy environment, select --source ros2, and optionally
--with-rokid --rokid-ble MAC. Ros2JazzySource documents topic names; normal ROS
remapping or its topics argument can override them. IMU channels use m/s²
and rad/s, joints use radians and N m, and FSR uses newtons. ROS messages are
mapped to host monotonic receipt time, not assumed to share a device clock.
Rokid sample timestamps are conservative request-time estimates.

Calibrated external FSR can be added after recording with attach_offline_fsr;
its timestamps must already be synchronized to the host monotonic domain.
It creates a checksum-bound sidecar without rewriting runtime inputs.

Existing training datasets ignore phase_valid and derive TO at phase 0.6;
measured HS/TO and masks remain in evaluation_labels. They use vision scores
as their synthetic-image fallback, while raw UVC pixels and Rokid WebP files
remain available in controller observations/artifacts for image preprocessing.
Hardware device operation is separate from offline compatibility testing.
"""
from .schema import (SCENARIO_TYPES, RawSyncSample, RokidFrameRecord,
                     TrialCollectionMeta)
from .sources import (SensorSource, MockSensorSource,
                      RokidGlassesCollectorSource, Ros2JazzySource)
from .collector import TrialDataCollector
from .labeler import FsrGaitLabeler, attach_offline_fsr
from .export import (RecordedTrial, load_recorded_trial,
                     export_training_manifest)

__all__ = [
    'SCENARIO_TYPES', 'RawSyncSample', 'RokidFrameRecord',
    'TrialCollectionMeta', 'SensorSource', 'MockSensorSource',
    'RokidGlassesCollectorSource', 'Ros2JazzySource', 'TrialDataCollector',
    'FsrGaitLabeler', 'attach_offline_fsr', 'RecordedTrial',
    'load_recorded_trial',
    'export_training_manifest',
]
