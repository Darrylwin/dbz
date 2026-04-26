"""
Asset loader: reads video files and exposes frames by index.
Frames are decoded once and cached in memory for smooth real-time playback.
"""

import cv2
import numpy as np
import logging
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class VideoAsset:
    path: str
    frames: list = field(default_factory=list)
    fps: float = 30.0
    width: int = 0
    height: int = 0

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def get_frame(self, index: int) -> Optional[np.ndarray]:
        if not self.frames:
            return None
        return self.frames[index % self.frame_count]


class AssetLoader:
    """
    Loads and caches all video assets at startup.
    Provides frame-level access for the renderers.
    """

    def __init__(self):
        self._cache: dict[str, VideoAsset] = {}

    def load(self, name: str, path: str) -> VideoAsset:
        """
        Decode all frames from a video file and cache them.
        Returns the VideoAsset object for later frame access.
        """
        if name in self._cache:
            return self._cache[name]

        logger.info("Loading asset '%s' from %s ...", name, path)

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video asset: {path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames: list[np.ndarray] = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)

        cap.release()

        asset = VideoAsset(path=path, frames=frames, fps=fps, width=width, height=height)
        self._cache[name] = asset

        logger.info(
            "Asset '%s' loaded: %d frames @ %.0ffps (%dx%d)",
            name, len(frames), fps, width, height,
        )
        return asset

    def get(self, name: str) -> Optional[VideoAsset]:
        return self._cache.get(name)
