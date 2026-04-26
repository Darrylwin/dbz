"""
Base overlay rendering.
Provides chroma key (black background removal) and alpha compositing
utilities shared by AuraRenderer and BeamRenderer.
"""

import cv2
import numpy as np


def remove_black_background(
        frame: np.ndarray,
        threshold: int = 30,
        blur_kernel: int = 5,
) -> np.ndarray:
    """
    Converts a BGR frame to BGRA by treating near-black pixels as transparent.
    Returns a BGRA image ready for compositing.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Build alpha mask: bright pixels are opaque, dark pixels are transparent
    _, alpha_raw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Soften edges for a cleaner composite
    if blur_kernel > 1:
        alpha = cv2.GaussianBlur(alpha_raw, (blur_kernel, blur_kernel), 0)
    else:
        alpha = alpha_raw

    bgra = cv2.cvtColor(frame, cv2.COLOR_BGR2BGRA)
    bgra[:, :, 3] = alpha
    return bgra


def composite_bgra_onto_bgr(
        base: np.ndarray,
        overlay_bgra: np.ndarray,
        x: int,
        y: int,
        blend_alpha: float = 1.0,
) -> np.ndarray:
    """
    Composites an BGRA overlay onto a BGR base image at position (x, y).
    Handles out-of-bound clipping automatically.
    blend_alpha scales the overlay's own alpha channel (additive intensity control).
    """
    oh, ow = overlay_bgra.shape[:2]
    bh, bw = base.shape[:2]

    # Compute clipped regions
    x1_src = max(0, -x)
    y1_src = max(0, -y)
    x2_src = min(ow, bw - x)
    y2_src = min(oh, bh - y)

    x1_dst = max(0, x)
    y1_dst = max(0, y)
    x2_dst = x1_dst + (x2_src - x1_src)
    y2_dst = y1_dst + (y2_src - y1_src)

    if x2_src <= x1_src or y2_src <= y1_src:
        return base

    roi_overlay = overlay_bgra[y1_src:y2_src, x1_src:x2_src]
    roi_base = base[y1_dst:y2_dst, x1_dst:x2_dst]

    alpha = (roi_overlay[:, :, 3] / 255.0 * blend_alpha)[..., np.newaxis]

    blended = (roi_overlay[:, :, :3] * alpha + roi_base * (1.0 - alpha)).astype(np.uint8)
    result = base.copy()
    result[y1_dst:y2_dst, x1_dst:x2_dst] = blended
    return result
