"""
Gesture recognizer implementing a state machine for the Kamehameha gesture.

States:
  IDLE       -> waiting for the user to bring both hands together
  CHARGING   -> hands are together; aura intensifies over time
  FIRING     -> hands separated after charge; beam is launched
  COOLDOWN   -> beam animation plays out; returns to IDLE
"""

import time
import logging
import math
from enum import Enum, auto
from dataclasses import dataclass, field

from core.pose_detector import PoseResult, PoseLandmark

logger = logging.getLogger(__name__)


class GestureState(Enum):
    IDLE = auto()
    CHARGING = auto()
    FIRING = auto()
    COOLDOWN = auto()


@dataclass
class GestureContext:
    state: GestureState = GestureState.IDLE
    charge_start_time: float = 0.0
    fire_start_time: float = 0.0
    charge_duration: float = 0.0
    # consecutive frames the hands-together condition is satisfied
    hands_together_streak: int = 0
    # consecutive frames the hands-apart condition is satisfied
    hands_apart_streak: int = 0
    # normalized midpoint between wrists when firing started
    fire_origin_x: float = 0.5
    fire_origin_y: float = 0.5


class GestureRecognizer:
    """
    Frame-by-frame gesture recognizer using a finite state machine.
    Call update() each frame with the current PoseResult.
    """

    def __init__(
            self,
            hands_together_threshold: float = 0.18,
            hands_together_frames: int = 8,
            hands_apart_frames: int = 5,
            min_charge_seconds: float = 0.8,
            beam_duration_seconds: float = 9.0,
    ):
        self._threshold = hands_together_threshold
        self._together_frames = hands_together_frames
        self._apart_frames = hands_apart_frames
        self._min_charge = min_charge_seconds
        self._beam_duration = beam_duration_seconds

        self.ctx = GestureContext()

    @property
    def state(self) -> GestureState:
        return self.ctx.state

    @property
    def charge_ratio(self) -> float:
        """Returns [0, 1] representing how charged the beam is."""
        if self.ctx.state not in (GestureState.CHARGING, GestureState.FIRING, GestureState.COOLDOWN):
            return 0.0
        elapsed = self.ctx.charge_duration or (time.time() - self.ctx.charge_start_time)
        return min(elapsed / 3.0, 1.0)  # fully charged in 3 seconds

    @property
    def beam_progress(self) -> float:
        """Returns [0, 1] representing beam playback progress."""
        if self.ctx.state not in (GestureState.FIRING, GestureState.COOLDOWN):
            return 0.0
        elapsed = time.time() - self.ctx.fire_start_time
        return min(elapsed / self._beam_duration, 1.0)

    def update(self, pose: PoseResult | None) -> GestureState:
        """
        Advance the state machine based on the current pose.
        Returns the new state.
        """
        ctx = self.ctx
        now = time.time()

        if self.ctx.state == GestureState.COOLDOWN:
            if now - ctx.fire_start_time >= self._beam_duration:
                logger.debug("Gesture -> IDLE (cooldown complete)")
                self.ctx = GestureContext()
            return ctx.state

        if pose is None:
            ctx.hands_together_streak = 0
            ctx.hands_apart_streak = 0
            return ctx.state

        wrist_dist = self._wrist_distance(pose)
        hands_together = wrist_dist is not None and wrist_dist < self._threshold

        if ctx.state == GestureState.IDLE:
            if hands_together:
                ctx.hands_together_streak += 1
                if ctx.hands_together_streak >= self._together_frames:
                    ctx.state = GestureState.CHARGING
                    ctx.charge_start_time = now
                    ctx.hands_together_streak = 0
                    logger.debug("Gesture -> CHARGING")
            else:
                ctx.hands_together_streak = 0

        elif ctx.state == GestureState.CHARGING:
            if hands_together:
                ctx.hands_apart_streak = 0
            else:
                ctx.hands_apart_streak += 1
                if ctx.hands_apart_streak >= self._apart_frames:
                    charge_time = now - ctx.charge_start_time
                    if charge_time >= self._min_charge:
                        ctx.charge_duration = charge_time
                        ctx.state = GestureState.FIRING
                        ctx.fire_start_time = now
                        ctx.fire_origin_x, ctx.fire_origin_y = self._wrist_midpoint(pose)
                        logger.debug("Gesture -> FIRING (charged %.2fs)", charge_time)
                    else:
                        # Not charged enough; cancel
                        self.ctx = GestureContext()
                        logger.debug("Gesture -> IDLE (charge too short)")

        elif ctx.state == GestureState.FIRING:
            if now - ctx.fire_start_time >= self._beam_duration:
                ctx.state = GestureState.COOLDOWN
                logger.debug("Gesture -> COOLDOWN")

        return ctx.state

    def _wrist_distance(self, pose: PoseResult) -> float | None:
        lw = pose.landmarks[PoseLandmark.LEFT_WRIST]
        rw = pose.landmarks[PoseLandmark.RIGHT_WRIST]
        if lw.visibility < 0.4 or rw.visibility < 0.4:
            return None
        return math.hypot(lw.x - rw.x, lw.y - rw.y)

    def _wrist_midpoint(self, pose: PoseResult) -> tuple[float, float]:
        lw = pose.landmarks[PoseLandmark.LEFT_WRIST]
        rw = pose.landmarks[PoseLandmark.RIGHT_WRIST]
        return ((lw.x + rw.x) / 2, (lw.y + rw.y) / 2)
