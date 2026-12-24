import math

import torch
from isaaclab.sensors import patterns
from isaaclab.utils.math import quat_from_euler_xyz
from locolab.assets.sensors.noisy_camera import NoisyRayCasterCameraCfg
from locolab.utils.noise import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthCorruptionNoiseCfg,
    DepthNormalizationCfg,
    GaussianBlurNoiseCfg,
    RandomSideMaskingCfg,
)

from proof_parkour.assets.sensors import (
    CORRUPTED_DEPTH_CAMERA_RAY_CASTER_MARKER_CFG,
    CorruptedDepthRayCasterCamera,
)


def depth_camera_cfg() -> NoisyRayCasterCameraCfg:
    """Simulated forward depth sensor with terrain-dependent corruption."""
    noise_pipeline = {
        "crop_and_resize": CropAndResizeCfg(crop_region=(2, 2, 2, 2)),
        "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
        "depth_artifact_noise": DepthArtifactNoiseCfg(
            artifacts_prob=0.0001,
            noise_value_choices=(0.0, 1.0),
        ),
        "depth_normalization": DepthNormalizationCfg(
            depth_range=(0.1, 2.0),
            normalize=True,
            output_range=(0.0, 1.0),
        ),
        "random_side_masking": RandomSideMaskingCfg(
            sides=("left", "right"),
            width_range=(0, 8),
            start_probability=0.02,
            duration_range=(2, 10),
            mask_value_choices=(0.0, 1.0),
        ),
    }
    noise_pipeline["depth_corruption"] = DepthCorruptionNoiseCfg(
        enabled=True,
        start_probability=0.01,
        duration_range=(2, 100),  # 0.1s to 5s at 20 Hz
        full_frame_value_choices=(0.0, 1.0),
        full_frame_probability=0.5,
        strong_noise_probability=0.3,
        strong_artifact_probability=0.2,
        strong_noise_std_range=(0.15, 0.45),
        strong_artifacts_prob=0.01,
        strong_artifacts_max_blocks=3,
        strong_artifacts_height_mean_std=[8.0, 2.0],
        strong_artifacts_width_mean_std=[8.0, 2.0],
        strong_artifact_value_choices=(0.0, 1.0),
    )
    return NoisyRayCasterCameraCfg(
        class_type=CorruptedDepthRayCasterCamera,
        prim_path="{ENV_REGEX_NS}/Robot/base",
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
        offset=NoisyRayCasterCameraCfg.OffsetCfg(
            pos=(0.30, 0.0, 0.08),  # Virtual camera in the base frame
            # World convention: +X forward, +Z up. Ray directions already use this frame.
            rot=tuple(
                float(value)
                for value in quat_from_euler_xyz(
                    torch.tensor(0.0),
                    torch.tensor(math.radians(30.0)),
                    torch.tensor(0.0),
                )
            ),
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(87) / 2),
            vertical_aperture=2 * math.tan(math.radians(58) / 2),
            width=48,
            height=27,
        ),
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        max_distance=2.0,
        update_period=0.05,  # 20 Hz; the observation skips every other frame
        debug_vis=False,
        visualizer_cfg=CORRUPTED_DEPTH_CAMERA_RAY_CASTER_MARKER_CFG,
        noise_pipeline=noise_pipeline,
        # 2 output frames, skip 2, max delay 1: (2 - 1) * 2 + 1 + 1 = 4
        data_histories={"distance_to_image_plane_noised": 4},
    )
