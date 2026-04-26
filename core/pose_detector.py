"""
Pose detector wrapping MediaPipe Pose.
Returns a clean PoseResult object used by the rest of the pipeline.
"""

import cv2
import mediapipe as mp
import numpy as np
import logging
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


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
        """Return pixel coordinates for a landmark index."""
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


# MediaPipe landmark indices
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


class PoseDetector:
    """
    Thin wrapper around MediaPipe Pose.
    Call detect() each frame to receive an optional PoseResult.
    """

    def __init__(
            self,
            model_complexity: int = 1,
            min_detection_confidence: float = 0.6,
            min_tracking_confidence: float = 0.6,
    ):
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        logger.info("PoseDetector initialized (complexity=%d)", model_complexity)

    def detect(self, frame_bgr: np.ndarray) -> Optional[PoseResult]:
        """
        Run pose detection on a BGR frame.
        Returns None if no pose is detected.
        """
        h, w = frame_bgr.shape[:2]

        # MediaPipe expects RGB
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False

        results = self._pose.process(frame_rgb)

        if not results.pose_landmarks:
            return None

        landmarks = [
            Landmark(
                x=lm.x,
                y=lm.y,
                z=lm.z,
                visibility=lm.visibility,
            )
            for lm in results.pose_landmarks.landmark
        ]

        return PoseResult(landmarks=landmarks, frame_width=w, frame_height=h)

    def draw_landmarks(self, frame_bgr: np.ndarray, pose: PoseResult) -> None:
        """Debug helper: draw skeleton on frame in-place."""
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles

        # Reconstruct mediapipe landmark list for drawing
        landmark_list = mp.framework.formats.landmark_pb2.NormalizedLandmarkList()
        for lm in pose.landmarks:
            proto_lm = landmark_list.landmark.add()
            proto_lm.x = lm.x
            proto_lm.y = lm.y
            proto_lm.z = lm.z

        mp_drawing.draw_landmarks(
            frame_bgr,
            landmark_list,
            self._mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
        )

    def close(self) -> None:
        self._pose.close()
