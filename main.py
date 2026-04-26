"""
Kamehameha App - main entry point.

Usage:
    python main.py

Controls:
    Q / ESC  - quit
    D        - toggle debug HUD
    R        - reset gesture state
"""

import sys
import os
import logging
import time
import cv2

sys.path.insert(0, os.path.dirname(__file__))

import config
from core.camera import Camera
from core.pose_detector import PoseDetector
from core.gesture_recognizer import GestureRecognizer, GestureState
from assets.asset_loader import AssetLoader
from rendering.aura_renderer import AuraRenderer
from rendering.beam_renderer import BeamRenderer
from rendering.hud_renderer import draw_hud
from assets.audio_manager import AudioManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def build_pipeline():
    """Initialize and return all components."""
    loader = AssetLoader()
    energy_asset = loader.load("energy", config.AURA_VIDEO_PATH)
    ultra_asset = loader.load("ultra", config.ULTRA_VIDEO_PATH)
    beam_asset = loader.load("beam", config.BEAM_VIDEO_PATH)

    camera = Camera(
        index=config.CAMERA_INDEX,
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
        fps=config.CAMERA_FPS,
    )

    detector = PoseDetector(
        model_complexity=config.POSE_MODEL_COMPLEXITY,
        min_detection_confidence=config.POSE_MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.POSE_MIN_TRACKING_CONFIDENCE,
    )

    recognizer = GestureRecognizer(
        hands_together_threshold=config.HANDS_TOGETHER_THRESHOLD,
        hands_together_frames=config.HANDS_TOGETHER_FRAMES_REQUIRED,
        hands_apart_frames=config.HANDS_APART_FRAMES_REQUIRED,
        min_charge_seconds=config.MIN_CHARGE_DURATION_SECONDS,
        beam_duration_seconds=config.BEAM_DISPLAY_DURATION_SECONDS,
    )

    aura_renderer = AuraRenderer(
        energy_asset=energy_asset,
        ultra_asset=ultra_asset,
        scale_factor=config.AURA_SCALE_FACTOR,
        ultra_scale_factor=config.ULTRA_SCALE_FACTOR,
        blend_alpha=config.AURA_BLEND_ALPHA,
        chroma_threshold=config.CHROMA_BLACK_THRESHOLD,
        chroma_blur=config.CHROMA_EDGE_BLUR_KERNEL,
    )

    beam_renderer = BeamRenderer(
        beam_asset=beam_asset,
        beam_height_ratio=config.BEAM_HEIGHT_RATIO,
        chroma_threshold=config.CHROMA_BLACK_THRESHOLD,
        chroma_blur=config.CHROMA_EDGE_BLUR_KERNEL,
    )

    audio = AudioManager(master_volume=0.9)
    audio.init()

    return camera, detector, recognizer, aura_renderer, beam_renderer, audio


def run():
    camera, detector, recognizer, aura_renderer, beam_renderer, audio = build_pipeline()

    show_debug = config.SHOW_GESTURE_DEBUG
    show_landmarks = config.SHOW_LANDMARKS

    camera.open()
    logger.info("Starting main loop. Press Q or ESC to quit.")

    try:
        while True:
            frame = camera.read()
            if frame is None:
                logger.warning("Empty frame received from camera.")
                time.sleep(0.01)
                continue

            # --- Pose detection ---
            pose = detector.detect(frame)

            # --- Gesture state machine ---
            state = recognizer.update(pose)
            ctx = recognizer.ctx
            charge_ratio = recognizer.charge_ratio
            beam_progress = recognizer.beam_progress

            # --- Audio ---
            audio.update(state, charge_ratio)

            # --- Render aura ---
            is_charged = charge_ratio >= 0.9
            if state in (GestureState.CHARGING, GestureState.FIRING, GestureState.COOLDOWN):
                frame = aura_renderer.render(
                    frame,
                    pose,
                    charge_ratio=charge_ratio,
                    use_ultra=is_charged,
                )

            # --- Render beam ---
            if state in (GestureState.FIRING, GestureState.COOLDOWN):
                frame = beam_renderer.render(frame, ctx, beam_progress)

            # --- Debug landmarks ---
            if show_landmarks and pose is not None:
                detector.draw_landmarks(frame, pose)

            # --- HUD ---
            frame = draw_hud(frame, state, charge_ratio, show_debug)

            cv2.imshow("Kamehameha", frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):  # Q or ESC
                break
            elif key == ord("d"):
                show_debug = not show_debug
            elif key == ord("l"):
                show_landmarks = not show_landmarks
            elif key == ord("r"):
                from core.gesture_recognizer import GestureContext
                recognizer.ctx = GestureContext()
                logger.info("Gesture state reset.")

    finally:
        camera.release()
        detector.close()
        audio.close()
        cv2.destroyAllWindows()
        logger.info("Application closed.")


if __name__ == "__main__":
    run()