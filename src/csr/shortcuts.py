"""Planting a shortcut at a known strength, and building counterfactual pairs.

A shortcut here is a property of the image that carries no anatomy: how it was encoded, or a
small tag in a corner. Each shortcut has K states, one per class. In training, an image of
class y is given state y with probability `strength` and a uniformly chosen other state
otherwise. At strength 1/K the state carries no information about the label, which is the
negative control.

Images are uint8 arrays, HxW (grey) or HxWx3 (colour).
"""

from __future__ import annotations

import io

import numpy as np
from PIL import Image


def assign_states(labels: np.ndarray, n_classes: int, strength: float,
                  rng: np.random.Generator) -> np.ndarray:
    """Give each sample a shortcut state that equals its label with probability `strength`."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1]")
    if n_classes < 2:
        raise ValueError("need at least two classes")
    labels = np.asarray(labels)
    if labels.min() < 0 or labels.max() >= n_classes:
        raise ValueError("labels out of range")
    agree = rng.random(labels.shape[0]) < strength
    # a uniformly chosen state that is NOT the label
    shift = rng.integers(1, n_classes, size=labels.shape[0])
    other = (labels + shift) % n_classes
    return np.where(agree, labels, other)


def counterfactual_states(labels: np.ndarray, n_classes: int,
                          rng: np.random.Generator) -> np.ndarray:
    """A state for each sample that points at a wrong class. Never equals the label."""
    return assign_states(labels, n_classes, 0.0, rng)


def jpeg_roundtrip(img: np.ndarray, quality: int) -> np.ndarray:
    """Encode to JPEG at `quality` and decode. The header is gone; only pixel traces remain."""
    if img.dtype != np.uint8:
        raise TypeError("expected uint8")
    if not 1 <= quality <= 100:
        raise ValueError("quality must be in [1, 100]")
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=quality, subsampling=0)
    buf.seek(0)
    return np.asarray(Image.open(buf))


def jpeg_qualities(n_classes: int, low: int = 50, high: int = 95) -> list[int]:
    """One quality factor per state, evenly spread. All are visually unremarkable."""
    return [int(round(q)) for q in np.linspace(low, high, n_classes)]


def apply_jpeg_state(img: np.ndarray, state: int, n_classes: int) -> np.ndarray:
    return jpeg_roundtrip(img, jpeg_qualities(n_classes)[state])


def apply_corner_tag(img: np.ndarray, state: int, n_classes: int, size: int = 8) -> np.ndarray:
    """A size x size patch in the top-left corner whose brightness encodes the state."""
    if img.dtype != np.uint8:
        raise TypeError("expected uint8")
    if not 0 <= state < n_classes:
        raise ValueError("state out of range")
    out = img.copy()
    value = int(round(255 * (state + 1) / n_classes))
    out[:size, :size, ...] = value
    return out


CHANNELS = {"jpeg": apply_jpeg_state, "tag": apply_corner_tag}


def make_pair(img: np.ndarray, channel: str, state_a: int, state_b: int,
              n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    """The same image under two shortcut states. Anatomy is identical by construction."""
    fn = CHANNELS[channel]
    return fn(img, state_a, n_classes), fn(img, state_b, n_classes)
