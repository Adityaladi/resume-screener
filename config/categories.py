"""
config/categories.py
--------------------
Job categories used by the AI Resume Screener model.

These categories are defined by the training data and must match
the label encoder classes used during model training.
"""

from utils.runtime_assets import MANIFEST

VALID_CATEGORIES = MANIFEST["labels"]
ARTIFACT_SHA256 = MANIFEST["pair"]["classifier.pkl"]["sha256"]
