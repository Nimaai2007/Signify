"""
Stratified splitting of (X, y) into train/val/test.

NOTE on a real limitation: this splits by CLIP, not by SIGNER. If your
dataset includes multiple clips of the same signer performing the same
gloss, a random split can put near-duplicate clips of the same person in
both train and test, which inflates reported accuracy versus how the model
would perform on a genuinely new signer. If your dataset's metadata
includes a signer/subject ID, prefer a group-aware split
(e.g. sklearn's GroupShuffleSplit keyed on signer ID) instead of this one.
"""

import numpy as np
from sklearn.model_selection import train_test_split


def stratified_split(X: np.ndarray, y: np.ndarray, val_size: float, test_size: float, seed: int):
    """
    Returns ((X_train, y_train), (X_val, y_val), (X_test, y_test)).
    val_size / test_size are fractions of the TOTAL dataset.
    """
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    # val_size was expressed as a fraction of the total; rescale relative to X_temp
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=relative_val_size, stratify=y_temp, random_state=seed
    )

    return (X_train, y_train), (X_val, y_val), (X_test, y_test)
