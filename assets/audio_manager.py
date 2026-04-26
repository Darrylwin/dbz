"""
Audio manager for the Kamehameha App.

Drives all in-app sounds using pygame.mixer, synchronized with the gesture
state machine. The manager is designed to be called once per frame from the
main loop — it reads the current GestureState and handles all transitions
internally, so the caller never has to manage audio lifecycle directly.

Sound map
---------
IDLE       -> silence
CHARGING   -> energy.wav loops, volume ramps up with charge_ratio
               ultra.wav crossfades in when charge_ratio >= 0.9
FIRING     -> kamehameha.wav plays once from the start
COOLDOWN   -> kamehameha.wav finishes naturally, then silence
"""

import os
import logging
import pygame

from core.gesture_recognizer import GestureState

logger = logging.getLogger(__name__)

SOUNDS_DIR = os.path.join(os.path.dirname(__file__), "sounds")

# Pygame mixer settings
_SAMPLE_RATE = 44100
_BUFFER_SIZE = 512
_CHANNELS = 2

# Channel allocation
_CH_ENERGY = 0
_CH_ULTRA = 1
_CH_BEAM = 2


class AudioManager:
    """
    Frame-driven audio manager.
    Call update() every frame with the current GestureState and charge_ratio.
    """

    def __init__(self, master_volume: float = 1.0):
        self._master = master_volume
        self._initialized = False
        self._prev_state: GestureState = GestureState.IDLE

        self._snd_energy: pygame.mixer.Sound | None = None
        self._snd_ultra: pygame.mixer.Sound | None = None
        self._snd_beam: pygame.mixer.Sound | None = None

        self._ch_energy: pygame.mixer.Channel | None = None
        self._ch_ultra: pygame.mixer.Channel | None = None
        self._ch_beam: pygame.mixer.Channel | None = None

    def init(self) -> bool:
        """
        Initialize pygame mixer and load all sound assets.
        Returns False if audio initialization fails (app continues without sound).
        """
        try:
            pygame.mixer.pre_init(
                frequency=_SAMPLE_RATE,
                size=-16,
                channels=_CHANNELS,
                buffer=_BUFFER_SIZE,
            )
            pygame.mixer.init()
            pygame.mixer.set_num_channels(4)

            self._snd_energy = self._load(os.path.join(SOUNDS_DIR, "energy.wav"))
            self._snd_ultra = self._load(os.path.join(SOUNDS_DIR, "ultra.wav"))
            self._snd_beam = self._load(os.path.join(SOUNDS_DIR, "kamehameha.wav"))

            self._ch_energy = pygame.mixer.Channel(_CH_ENERGY)
            self._ch_ultra = pygame.mixer.Channel(_CH_ULTRA)
            self._ch_beam = pygame.mixer.Channel(_CH_BEAM)

            self._initialized = True
            logger.info("AudioManager initialized (pygame mixer %s)", pygame.mixer.get_init())
            return True

        except Exception as exc:
            logger.warning("AudioManager init failed — running without audio. Reason: %s", exc)
            return False

    def update(self, state: GestureState, charge_ratio: float) -> None:
        """
        Synchronize audio state with the current gesture state.
        Must be called once per frame.
        """
        if not self._initialized:
            return

        prev = self._prev_state

        # --- IDLE ---
        if state == GestureState.IDLE:
            if prev != GestureState.IDLE:
                self._stop_all()

        # --- CHARGING ---
        elif state == GestureState.CHARGING:
            if prev == GestureState.IDLE:
                # Start energy loop from the beginning
                self._play_loop(self._ch_energy, self._snd_energy)

            # Ramp energy volume with charge_ratio (min 30% so it feels alive immediately)
            energy_vol = 0.3 + 0.7 * charge_ratio
            self._set_vol(self._ch_energy, energy_vol)

            # Crossfade ultra aura sound in when nearly fully charged
            if charge_ratio >= 0.9:
                if not self._ch_ultra.get_busy():
                    self._play_loop(self._ch_ultra, self._snd_ultra)
                ultra_vol = (charge_ratio - 0.9) / 0.1  # [0, 1] over the last 10%
                self._set_vol(self._ch_ultra, ultra_vol)
            else:
                self._ch_ultra.stop()

        # --- FIRING ---
        elif state == GestureState.FIRING:
            if prev == GestureState.CHARGING:
                # Cut charge sounds, fire the beam
                self._ch_energy.stop()
                self._ch_ultra.stop()
                self._play_once(self._ch_beam, self._snd_beam)

        # --- COOLDOWN ---
        elif state == GestureState.COOLDOWN:
            # Beam channel plays out naturally; nothing to do here
            pass

        self._prev_state = state

    def set_master_volume(self, volume: float) -> None:
        """Adjust master volume in [0.0, 1.0] at runtime."""
        self._master = max(0.0, min(1.0, volume))
        # Re-apply to active channels
        if self._ch_energy and self._ch_energy.get_busy():
            self._ch_energy.set_volume(self._master)
        if self._ch_ultra and self._ch_ultra.get_busy():
            self._ch_ultra.set_volume(self._master)
        if self._ch_beam and self._ch_beam.get_busy():
            self._ch_beam.set_volume(self._master)

    def close(self) -> None:
        """Stop all audio and shut down the mixer."""
        if not self._initialized:
            return
        self._stop_all()
        pygame.mixer.quit()
        logger.info("AudioManager closed.")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load(self, path: str) -> pygame.mixer.Sound | None:
        if not os.path.exists(path):
            logger.warning("Sound file not found: %s", path)
            return None
        sound = pygame.mixer.Sound(path)
        return sound

    def _play_loop(self, channel: pygame.mixer.Channel, sound: pygame.mixer.Sound | None) -> None:
        if channel is None or sound is None:
            return
        channel.play(sound, loops=-1)
        channel.set_volume(self._master)

    def _play_once(self, channel: pygame.mixer.Channel, sound: pygame.mixer.Sound | None) -> None:
        if channel is None or sound is None:
            return
        channel.play(sound, loops=0)
        channel.set_volume(self._master)

    def _set_vol(self, channel: pygame.mixer.Channel | None, ratio: float) -> None:
        if channel is None:
            return
        channel.set_volume(max(0.0, min(1.0, ratio * self._master)))

    def _stop_all(self) -> None:
        for ch in (self._ch_energy, self._ch_ultra, self._ch_beam):
            if ch is not None:
                ch.stop()
