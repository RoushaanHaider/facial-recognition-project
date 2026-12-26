import cv2
import numpy as np
import torch

SIZE = 112

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
eye_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

if detector.empty():
    raise RuntimeError("OpenCV frontal-face cascade could not be loaded.")


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def non_max_suppression(boxes, iou_threshold=0.35):
    """Remove highly overlapping Haar boxes for the same apparent face."""
    ordered = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)
    kept = []
    for box in ordered:
        if all(_iou(box, previous) < iou_threshold for previous in kept):
            kept.append(box)
    return kept


def _has_eye_pair(bgr, box):
    """
    Conservative face-like-region heuristic. Not a face-identity classifier:
    profiles, glasses, occlusion and poor lighting can cause false rejection.
    """
    x, y, w, h = box
    roi = bgr[y:y + h, x:x + w]
    if roi.size == 0:
        return False

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    eyes = eye_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(max(8, w // 12), max(8, h // 12))
    )

    centers = []
    for ex, ey, ew, eh in eyes:
        cx, cy = ex + ew / 2.0, ey + eh / 2.0
        if cy < h * 0.70:
            centers.append((cx, cy))

    for i, (x1, y1) in enumerate(centers):
        for x2, y2 in centers[i + 1:]:
            separation = abs(x1 - x2)
            if separation >= w * 0.18 and abs(y1 - y2) <= h * 0.25:
                return True
    return False


def detect_faces(bgr, require_eye_pair=True):
    """
    Detect frontal faces. Returns integer (x, y, width, height) tuples.
    `require_eye_pair` helps suppress some object false positives, but may
    reject profiles/occluded faces; set False if the use case requires them.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        return []
    if bgr.ndim != 3 or bgr.shape[2] != 3:
        return []

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    min_side = max(40, int(min(bgr.shape[:2]) * 0.08))
    raw = detector.detectMultiScale(
        gray,
        scaleFactor=1.12,
        minNeighbors=7,
        minSize=(min_side, min_side),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    candidates = []
    height, width = bgr.shape[:2]
    for item in raw:
        x, y, w, h = map(int, item)
        if w <= 0 or h <= 0:
            continue
        # Discard implausibly shaped or clipped regions.
        ratio = w / float(h)
        if not 0.72 <= ratio <= 1.32:
            continue
        if x < 0 or y < 0 or x + w > width or y + h > height:
            continue
        if require_eye_pair and not _has_eye_pair(bgr, (x, y, w, h)):
            continue
        candidates.append((x, y, w, h))

    return non_max_suppression(candidates)


def crop_face(bgr, box):
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        raise ValueError("Input image is empty.")

    x, y, w, h = map(int, box)
    image_h, image_w = bgr.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(image_w, x + w), min(image_h, y + h)

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Invalid face coordinates.")

    face = bgr[y1:y2, x1:x2]
    if face.size == 0:
        raise ValueError("Detected face crop is empty.")

    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    return cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(rgb):
    if rgb is None or rgb.shape != (SIZE, SIZE, 3):
        raise ValueError(f"Expected RGB image with shape ({SIZE}, {SIZE}, 3).")
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float()
    return (x / 255.0 - 0.5) / 0.5
