"""
Central configuration for the Kamehameha App.
All tunable parameters are defined here to avoid magic values in code.
"""

import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets", "videos")

# MediaPipe pose landmarker model (.task file, downloaded automatically on first run)
POSE_MODEL_PATH = os.path.join(BASE_DIR, "assets", "pose_landmarker_full.task")

# --- Camera ---
CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30

# --- MediaPipe Pose ---
POSE_MIN_DETECTION_CONFIDENCE = 0.6
POSE_MIN_TRACKING_CONFIDENCE = 0.6
POSE_MODEL_COMPLEXITY = 1  # 0=lite, 1=full, 2=heavy

# --- Gesture Recognition ---
# Distance threshold between both wrists to trigger charge (normalized, 0-1)
HANDS_TOGETHER_THRESHOLD = 0.18
# Number of consecutive frames the hands-together condition must hold
HANDS_TOGETHER_FRAMES_REQUIRED = 8
# Number of consecutive frames of separation to trigger the beam fire
HANDS_APART_FRAMES_REQUIRED = 5
# Minimum charge duration in seconds before firing is allowed
MIN_CHARGE_DURATION_SECONDS = 0.8

# --- Aura ---
AURA_VIDEO_PATH = os.path.join(ASSETS_DIR, "energy.mp4")
# Aura is scaled relative to the torso bounding box
AURA_SCALE_FACTOR = 2.2
# Blend alpha for the aura composite (0-1); real transparency comes from chroma key
AURA_BLEND_ALPHA = 0.85

# --- Ultra Aura (charged state) ---
ULTRA_VIDEO_PATH = os.path.join(ASSETS_DIR, "ultra.mp4")
ULTRA_SCALE_FACTOR = 1.8
ULTRA_BLEND_ALPHA = 0.9

# --- Kamehameha Beam ---
BEAM_VIDEO_PATH = os.path.join(ASSETS_DIR, "kamehameha.mp4")
# Beam height as a fraction of the output frame height
BEAM_HEIGHT_RATIO = 0.22
# Duration in seconds the beam stays visible after firing
BEAM_DISPLAY_DURATION_SECONDS = 9.0

# --- Chroma key (green/black screen removal from assets) ---
# The energy/beam assets use a black background; we remove near-black pixels.
CHROMA_BLACK_THRESHOLD = 30  # pixels below this luminance are treated as transparent
CHROMA_EDGE_BLUR_KERNEL = 5  # blur kernel for soft edges

# --- Debug ---
SHOW_LANDMARKS = False
SHOW_GESTURE_DEBUG = True
