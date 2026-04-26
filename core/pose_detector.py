"""
Pose detector wrapping MediaPipe Pose.
Returns a clean PoseResult object used by the rest of the pipeline.
"""

import os
import urllib.request
import logging
import time

import cv2
import mediapipe as mp
import numpy as np
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)
_MODEL_FILENAME = "pose_landmarker_full.task"


@dataclass
class Landmark:
    x: float  # normalized [0, 1]
    y: float  # normalized [0, 1]
    z: float
    visibility: float


@dataclass
class PoseResult:
    landmarks: list[Landmark]
    frame_width: int
    frame_height: int

    def pixel(self, index: int) -> tuple[int, int]:
        lm = self.landmarks[index]
        return (
            int(lm.x * self.frame_width),
            int(lm.y * self.frame_height),
        )

    def normalized(self, index: int) -> tuple[float, float]:
        lm = self.landmarks[index]
        return (lm.x, lm.y)

    def is_visible(self, index: int, threshold: float = 0.5) -> bool:
        return self.landmarks[index].visibility >= threshold


class PoseLandmark:
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


def _download_model(dest_path: str) -> None:
    """
    Download the pose landmarker model file if not already present.
    Prints progress to stdout since this only runs once.
    """
    if os.path.isfile(dest_path):
        return

    print(f"[MediaPipe] Model not found at: {dest_path}")
    print(f"[MediaPipe] Downloading from Google Storage (~12MB)...")

    try:
        def _reporthook(count, block_size, total_size):
            if total_size > 0:
                pct = min(count * block_size * 100 // total_size, 100)
                print(f"\r  {pct}%", end="", flush=True)

        urllib.request.urlretrieve(_MODEL_URL, dest_path, reporthook=_reporthook)
        print("\n[MediaPipe] Download complete.")
    except Exception as exc:
        print(f"\n[MediaPipe] Auto-download failed: {exc}")
        print(f"\nPlease download the model manually and place it at:\n  {dest_path}\n")
        print(f"Download URL:\n  {_MODEL_URL}\n")
        raise RuntimeError("MediaPipe model file missing.") from exc


class PoseDetector:
    """
    Thin wrapper around MediaPipe PoseLandmarker (Tasks API).
    Uses VIDEO running mode for per-frame webcam processing.
    Call detect() each frame; returns an optional PoseResult.
    """

    def __init__(
            self,
            model_path: str,
            min_detection_confidence: float = 0.6,
            min_tracking_confidence: float = 0.6,
    ):
        _download_model(model_path)

        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self._landmarker = PoseLandmarker.create_from_options(options)
        logger.info("PoseDetector initialized (Tasks API, VIDEO mode)")

    def detect(self, frame_bgr: np.ndarray) -> Optional[PoseResult]:
        """
        Run pose detection on a BGR frame.
        Returns None if no pose is detected.
        """
        h, w = frame_bgr.shape[:2]

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # VIDEO mode requires a monotonically increasing timestamp in milliseconds
        timestamp_ms = int(time.monotonic() * 1000)

        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks or len(result.pose_landmarks) == 0:
            return None

        raw_landmarks = result.pose_landmarks[0]

        landmarks = [
            Landmark(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility if hasattr(lm, "visibility") else 1.0,
            )
            for lm in raw_landmarks
        ]

        return PoseResult(landmarks=landmarks, frame_width=w, frame_height=h)

    def draw_landmarks(self, frame_bgr: np.ndarray, pose: PoseResult) -> None:
        """Debug helper: draw skeleton joints on frame in-place."""
        for lm in pose.landmarks:
            if lm.visibility < 0.4:
                continue
            px = int(lm.x * frame_bgr.shape[1])
            py = int(lm.y * frame_bgr.shape[0])
            cv2.circle(frame_bgr, (px, py), 4, (0, 255, 0), -1)

    def close(self) -> None:
        self._landmarker.close()
