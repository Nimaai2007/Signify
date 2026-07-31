"""
Temporal smoothing / debouncing for real-time inference.

Without this, a single misclassified frame-window can cause the displayed
gloss to flicker rapidly between predictions. This module implements simple
majority-vote smoothing over a sliding window, plus a minimum-gap rule so
the same gloss isn't re-emitted every frame while the signer holds a pose.
"""

from collections import deque, Counter


class PredictionSmoother:
    def __init__(self, window_size: int, min_gap_frames: int):
        self.window_size = window_size
        self.min_gap_frames = min_gap_frames
        self.recent_predictions = deque(maxlen=window_size)
        self.frames_since_last_emit = min_gap_frames  # allow immediate first emit
        self.last_emitted_gloss = None

    def update(self, predicted_gloss: str):
        """
        Feed in the latest raw per-window prediction. Returns the gloss to
        DISPLAY/EMIT this frame, or None if nothing new should be emitted
        (e.g. still within min_gap_frames of the last emission, or the
        majority vote hasn't stabilized on a value different from what
        was last emitted).
        """
        self.recent_predictions.append(predicted_gloss)
        self.frames_since_last_emit += 1

        if len(self.recent_predictions) < self.window_size:
            return None  # not enough history yet to vote confidently

        majority_gloss, count = Counter(self.recent_predictions).most_common(1)[0]

        if majority_gloss is None:
            return None

        stable_majority = count > (self.window_size // 2)
        is_new_gloss = majority_gloss != self.last_emitted_gloss
        gap_satisfied = self.frames_since_last_emit >= self.min_gap_frames

        if stable_majority and is_new_gloss and gap_satisfied:
            self.last_emitted_gloss = majority_gloss
            self.frames_since_last_emit = 0
            return majority_gloss

        return None
