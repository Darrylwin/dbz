"""
Beam rendering.
Composites the kamehameha beam starting from the user's wrist midpoint
and extending horizontally across the frame (mirrored camera = beam goes right).
"""

import cv2
import numpy as np
import time
import logging

from assets.asset_loader import VideoAsset
from core.gesture_recognizer import GestureContext
from rendering.overlay_renderer import remove_black_background, composite_bgra_onto_bgr

logger = logging.getLogger(__name__)


class BeamRenderer:
    """
    Renders the kamehameha beam anchored to the wrist midpoint recorded
    at the moment of firing.
    The beam grows from the origin toward the right edge of the frame.
    """

    def __init__(
            self,
            beam_asset: VideoAsset,
            beam_height_ratio: float = 0.22,
            chroma_threshold: int = 30,
            chroma_blur: int = 5,
    ):
        self._asset = beam_asset
        self._height_ratio = beam_height_ratio
        self._chroma_threshold = chroma_threshold
        self._chroma_blur = chroma_blur

        self._fire_start: float | None = None

    def render(
            self,
            frame: np.ndarray,
            gesture_ctx: GestureContext,
            beam_progress: float,
    ) -> np.ndarray:
        """
        Composites the beam onto the frame.
        beam_progress [0, 1] advances the animation through the asset.
        """
        fh, fw = frame.shape[:2]

        beam_h = int(fh * self._height_ratio)
        beam_h = max(beam_h, 40)

        # Origin in pixel space, anchored to the wrist midpoint at fire time
        origin_x = int(gesture_ctx.fire_origin_x * fw)
        origin_y = int(gesture_ctx.fire_origin_y * fh)

        # Beam stretches from origin to right edge of frame
        beam_w = fw - origin_x
        if beam_w <= 0:
            return frame

        # Select the current frame from the beam asset
        total_frames = self._asset.frame_count
        frame_index = int(beam_progress * (total_frames - 1))
        asset_frame = self._asset.get_frame(frame_index)
        if asset_frame is None:
            return frame

        # Scale beam asset to target size
        beam_resized = cv2.resize(asset_frame, (beam_w, beam_h))
        beam_bgra = remove_black_background(
            beam_resized,
            threshold=self._chroma_threshold,
            blur_kernel=self._chroma_blur,
        )

        # Grow-in effect: beam width expands over the first 20% of progress
        grow_ratio = min(beam_progress / 0.20, 1.0)
        visible_w = int(beam_w * grow_ratio)
        if visible_w <= 0:
            return frame

        # Mask only the visible portion (left to right growth)
        mask = np.zeros((beam_h, beam_w), dtype=np.uint8)
        mask[:, :visible_w] = 255
        beam_bgra[:, :, 3] = cv2.bitwise_and(beam_bgra[:, :, 3], mask)

        y = origin_y - beam_h // 2
        return composite_bgra_onto_bgr(frame, beam_bgra, origin_x, y, blend_alpha=1.0)
