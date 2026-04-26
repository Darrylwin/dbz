"""
Aura rendering.
Places the Super Saiyan energy aura around the detected user body.
The aura scales and positions itself relative to the torso bounding box
derived from pose landmarks.
"""

import cv2
import numpy as np
import time
import logging

from assets.asset_loader import VideoAsset
from core.pose_detector import PoseResult, PoseLandmark
from rendering.overlay_renderer import remove_black_background, composite_bgra_onto_bgr

logger = logging.getLogger(__name__)


class AuraRenderer:
    """
    Renders the Super Saiyan aura overlay, anchored to the user's torso.
    Supports two aura assets: the base energy aura and the ultra aura for
    fully charged state.
    """

    def __init__(
            self,
            energy_asset: VideoAsset,
            ultra_asset: VideoAsset,
            scale_factor: float = 2.2,
            ultra_scale_factor: float = 1.8,
            blend_alpha: float = 0.85,
            chroma_threshold: int = 30,
            chroma_blur: int = 5,
    ):
        self._energy = energy_asset
        self._ultra = ultra_asset
        self._scale = scale_factor
        self._ultra_scale = ultra_scale_factor
        self._blend = blend_alpha
        self._chroma_threshold = chroma_threshold
        self._chroma_blur = chroma_blur

        self._start_time = time.time()

    def render(
            self,
            frame: np.ndarray,
            pose: PoseResult | None,
            charge_ratio: float = 0.0,
            use_ultra: bool = False,
    ) -> np.ndarray:
        """
        Composites the aura onto the frame.
        charge_ratio [0, 1] controls aura intensity (scale + alpha).
        use_ultra switches to the ultra aura asset when fully charged.
        """
        if pose is None:
            return frame

        torso_box = self._compute_torso_box(pose)
        if torso_box is None:
            return frame

        cx, cy, torso_w, torso_h = torso_box

        asset = self._ultra if use_ultra else self._energy
        scale = self._ultra_scale if use_ultra else self._scale

        # Aura pulses slightly with charge
        pulse = 1.0 + 0.15 * np.sin(time.time() * 6.0) * charge_ratio
        target_size = int(torso_w * scale * pulse)

        aura_frame = self._get_current_frame(asset)
        if aura_frame is None:
            return frame

        aura_resized = cv2.resize(aura_frame, (target_size, target_size))
        aura_bgra = remove_black_background(
            aura_resized,
            threshold=self._chroma_threshold,
            blur_kernel=self._chroma_blur,
        )

        # Boost alpha with charge level
        effective_alpha = self._blend * (0.5 + 0.5 * charge_ratio)

        x = cx - target_size // 2
        y = cy - target_size // 2

        return composite_bgra_onto_bgr(frame, aura_bgra, x, y, effective_alpha)

    def _get_current_frame(self, asset: VideoAsset) -> np.ndarray | None:
        elapsed = time.time() - self._start_time
        frame_index = int(elapsed * asset.fps)
        return asset.get_frame(frame_index)

    def _compute_torso_box(
            self, pose: PoseResult
    ) -> tuple[int, int, int, int] | None:
        """
        Compute (center_x, center_y, width, height) of the torso bounding box
        using shoulders and hips.
        """
        indices = [
            PoseLandmark.LEFT_SHOULDER,
            PoseLandmark.RIGHT_SHOULDER,
            PoseLandmark.LEFT_HIP,
            PoseLandmark.RIGHT_HIP,
        ]

        visible = [i for i in indices if pose.is_visible(i, 0.4)]
        if len(visible) < 2:
            return None

        px = [pose.pixel(i)[0] for i in visible]
        py = [pose.pixel(i)[1] for i in visible]

        cx = (min(px) + max(px)) // 2
        cy = (min(py) + max(py)) // 2
        w = max(px) - min(px)
        h = max(py) - min(py)

        # Use the larger dimension for a square bounding box
        size = max(w, h, 80)
        return cx, cy, size, size
