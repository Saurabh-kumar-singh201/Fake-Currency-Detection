from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


STANDARD_SIZE = (900, 400)


@dataclass
class ProcessedImage:
    original: np.ndarray
    resized: np.ndarray
    grayscale: np.ndarray


def load_image(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {image_path}")
    return image


def preprocess_image(image: np.ndarray, size: tuple[int, int] = STANDARD_SIZE) -> ProcessedImage:
    resized = cv2.resize(image, size)
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    grayscale = cv2.GaussianBlur(grayscale, (5, 5), 0)
    return ProcessedImage(original=image, resized=resized, grayscale=grayscale)


def align_image(reference_gray: np.ndarray, test_gray: np.ndarray) -> np.ndarray:
    warp_mode = cv2.MOTION_EUCLIDEAN
    warp_matrix = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)

    try:
        _, warp_matrix = cv2.findTransformECC(reference_gray, test_gray, warp_matrix, warp_mode, criteria)
        aligned = cv2.warpAffine(
            test_gray,
            warp_matrix,
            (reference_gray.shape[1], reference_gray.shape[0]),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return aligned
    except cv2.error:
        return test_gray


def threshold_difference(diff_map: np.ndarray) -> np.ndarray:
    diff_uint8 = (diff_map * 255).astype("uint8")
    _, thresholded = cv2.threshold(diff_uint8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), dtype=np.uint8)
    thresholded = cv2.morphologyEx(thresholded, cv2.MORPH_CLOSE, kernel, iterations=2)
    return thresholded


def annotate_regions(reference_bgr: np.ndarray, test_bgr: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    reference_marked = reference_bgr.copy()
    test_marked = test_bgr.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    meaningful_regions = 0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 120:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(reference_marked, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.rectangle(test_marked, (x, y), (x + w, y + h), (0, 0, 255), 2)
        meaningful_regions += 1

    return reference_marked, test_marked, meaningful_regions

