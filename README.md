# Dbz

<img src="demo.jpg" width="500" alt="demo image">

A real-time augmented reality experience that lets you unleash Goku's signature
Kamehameha wave using just your webcam.

Bring both hands together. Charge. Release. Fire.

---

## How it works

The app tracks your body using MediaPipe Pose, watches for the classic
Kamehameha charging gesture, then overlays the Super Saiyan aura and beam
on your live camera feed using frame-by-frame alpha compositing.

```
Camera → Pose Detection → Gesture FSM → Composite Renderer → Display
                                              ↑
                                        Audio Manager
```

### Gesture phases

| Phase     | What you do                          | What happens on screen              |
|-----------|--------------------------------------|-------------------------------------|
| IDLE      | Nothing                              | Clean camera feed                   |
| CHARGING  | Both hands together, hold            | Golden aura wraps around your body  |
| (charged) | Still holding after ~3s              | Aura switches to ultra white-gold   |
| FIRING    | Separate your hands outward          | Kamehameha beam shoots across frame |
| COOLDOWN  | Beam plays out (~9s)                 | Returns to idle automatically       |

---

## Project structure

```
kamehameha_app/
├── main.py                        # Entry point and main loop
├── config.py                      # All tunable parameters
├── requirements.txt
│
├── core/
│   ├── camera.py                  # Camera capture (mirrored)
│   ├── pose_detector.py           # MediaPipe Pose wrapper → PoseResult
│   └── gesture_recognizer.py      # Finite state machine (IDLE/CHARGING/FIRING/COOLDOWN)
│
├── rendering/
│   ├── overlay_renderer.py        # Black-screen chroma key + alpha compositing
│   ├── aura_renderer.py           # Super Saiyan aura anchored to torso
│   ├── beam_renderer.py           # Kamehameha beam anchored to wrists
│   └── hud_renderer.py            # Debug HUD (state label, charge bar, hint)
│
└── assets/
    ├── asset_loader.py            # Decodes video assets → frame cache
    ├── audio_manager.py           # pygame-based audio, synced to gesture states
    ├── energy.mp4                 # Super Saiyan golden aura loop
    ├── kamehameha.mp4             # Kamehameha beam animation
    ├── ultra.mp4                  # Ultra aura (fully charged state)
    └── sounds/
        ├── energy.wav             # Audio extracted from energy.mp4
        ├── kamehameha.wav         # Audio extracted from kamehameha.mp4
        └── ultra.wav              # Audio extracted from ultra.mp4
```

---

## Setup

**Requirements:** Python 3.10+, a webcam, and ffmpeg installed on your system.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Extract audio from your video assets (run once)
mkdir -p assets/sounds

ffmpeg -i assets/energy.mp4     -vn -acodec pcm_s16le -ar 44100 -ac 2 assets/sounds/energy.wav
ffmpeg -i assets/kamehameha.mp4 -vn -acodec pcm_s16le -ar 44100 -ac 2 assets/sounds/kamehameha.wav
ffmpeg -i assets/ultra.mp4      -vn -acodec pcm_s16le -ar 44100 -ac 2 assets/sounds/ultra.wav

# 3. Run
python main.py
```

---

## Controls

| Key       | Action                         |
|-----------|--------------------------------|
| `Q` / `ESC` | Quit                        |
| `D`       | Toggle debug HUD               |
| `L`       | Toggle MediaPipe skeleton      |
| `R`       | Reset gesture state            |

---

## Tuning

Everything lives in `config.py`. The most impactful parameters:

```python
# How close your hands need to be to start charging (0.0 - 1.0, normalized)
# Increase if charging triggers too easily, decrease if it's hard to trigger
HANDS_TOGETHER_THRESHOLD = 0.18

# How many consecutive frames the condition must hold before transitioning
# Increase to require a more deliberate gesture
HANDS_TOGETHER_FRAMES_REQUIRED = 8

# Luminance cutoff for black-screen removal on the video assets
# Raise to 40-50 if you see black halos around the aura
CHROMA_BLACK_THRESHOLD = 30

# Beam height as a fraction of the frame height
BEAM_HEIGHT_RATIO = 0.22
```

---

## Architecture notes

**`GestureRecognizer`** is a pure state machine with no OpenCV dependency.
It only speaks in normalized coordinates, so it could be tested headlessly
or ported to another tracking backend without touching the renderers.

**`AuraRenderer`** computes a torso bounding box from shoulder + hip landmarks
and scales the aura proportionally. A `sin`-based pulse tied to `time.time()`
gives the aura a breathing feel that intensifies with charge level.

**`BeamRenderer`** captures the wrist midpoint at the exact frame of firing and
holds it for the entire beam duration. The beam grows left-to-right over the
first 20% of playback via a sliding alpha mask.

**`AudioManager`** runs completely independently of the renderers. It receives
only `(GestureState, charge_ratio)` per frame and handles all channel
transitions, volume ramps, and crossfades internally. If audio init fails
(no audio device, missing files), the app continues silently.

---

## Dependencies

| Library    | Use                                       |
|------------|-------------------------------------------|
| opencv-python | Camera capture, image compositing, display |
| mediapipe  | Real-time body pose estimation            |
| numpy      | Frame-level alpha blending                |
| pygame     | Audio playback (mixer channels)           |