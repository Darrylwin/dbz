"""
HUD renderer: draws debug and status information on the frame.
"""

import cv2
import numpy as np

from core.gesture_recognizer import GestureState

_COLORS = {
    GestureState.IDLE: (200, 200, 200),
    GestureState.CHARGING: (0, 200, 255),
    GestureState.FIRING: (0, 80, 255),
    GestureState.COOLDOWN: (100, 100, 255),
}


def draw_hud(
        frame: np.ndarray,
        state: GestureState,
        charge_ratio: float,
        show_debug: bool = True,
) -> np.ndarray:
    if not show_debug:
        return frame

    h, w = frame.shape[:2]
    color = _COLORS.get(state, (255, 255, 255))

    # State label
    cv2.putText(
        frame,
        f"State: {state.name}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )

    # Charge bar
    bar_x, bar_y, bar_w, bar_h = 20, 60, 200, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    filled_w = int(bar_w * charge_ratio)
    if filled_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled_w, bar_y + bar_h), color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)
    cv2.putText(frame, "Charge", (bar_x + bar_w + 8, bar_y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    # Instruction hint
    if state == GestureState.IDLE:
        hint = "Bring both hands together to charge"
    elif state == GestureState.CHARGING:
        hint = "Hold... then release to fire!"
    elif state == GestureState.FIRING:
        hint = "KAMEHAMEHA!"
    else:
        hint = ""

    if hint:
        cv2.putText(frame, hint, (20, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

    return frame
