from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from skimage.metrics import structural_similarity

from currency_detector.image_utils import (
    align_image,
    annotate_regions,
    load_image,
    preprocess_image,
    threshold_difference,
)


@dataclass
class DetectionResult:
    score: float
    decision: str
    differences_found: int
    reference_preview: np.ndarray
    test_preview: np.ndarray
    diff_preview: np.ndarray
    mask_preview: np.ndarray
    message: str


class CurrencyDetector:
    def __init__(self, similarity_threshold: float = 0.92) -> None:
        self.similarity_threshold = similarity_threshold

    def detect(self, reference_path: str, test_path: str) -> DetectionResult:
        reference_image = load_image(reference_path)
        test_image = load_image(test_path)

        reference = preprocess_image(reference_image)
        test = preprocess_image(test_image)
        aligned_test_gray = align_image(reference.grayscale, test.grayscale)

        score, diff = structural_similarity(reference.grayscale, aligned_test_gray, full=True)
        mask = threshold_difference(diff)

        aligned_test_bgr = cv2.cvtColor(aligned_test_gray, cv2.COLOR_GRAY2BGR)
        reference_marked, test_marked, differences_found = annotate_regions(reference.resized, aligned_test_bgr, mask)
        diff_preview = cv2.applyColorMap((diff * 255).astype("uint8"), cv2.COLORMAP_JET)
        mask_preview = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

        is_authentic = score >= self.similarity_threshold and differences_found <= 6
        decision = "Authentic" if is_authentic else "Potentially Counterfeit"
        message = (
            "High structural similarity with limited suspicious regions."
            if is_authentic
            else "Noticeable deviations detected versus the reference note."
        )

        return DetectionResult(
            score=score,
            decision=decision,
            differences_found=differences_found,
            reference_preview=reference_marked,
            test_preview=test_marked,
            diff_preview=diff_preview,
            mask_preview=mask_preview,
            message=message,
        )
