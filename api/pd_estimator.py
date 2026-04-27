"""
Pupillary Distance (PD) Estimator — Prototype

Takes a face photo where the user is holding a US penny directly below one
of their eyes (on the cheekbone) and estimates the distance between their
pupils in millimeters.

Method:
    1. Detect facial landmarks with MediaPipe FaceLandmarker to find iris
       centers and establish the search region for the penny.
    2. Detect the penny using Hough circles, searching only in the region
       below the eyes where the penny should be.
    3. Convert pixel distance between iris centers into millimeters using the
       penny as a known-size reference.

US penny diameter: 19.05 mm (this is fixed by the US Mint).

Why under the eye: the cheekbone is essentially coplanar with the iris, so
the penny and the pupils are at the same depth from the camera. Placing the
penny on the forehead introduces a depth error (the forehead protrudes
10-20 mm further) that skews the scale.

Usage:
    python pd_estimator.py path/to/photo.jpg
    python pd_estimator.py path/to/photo.jpg --debug  # saves annotated image

How to take the photo:
    - Hold the penny flat against your cheekbone, directly below either eye.
    - Face the camera straight on — no head tilt or rotation.
    - Keep the penny face-on to the camera (don't angle it toward you).
    - Use even, diffuse lighting. Glare on the penny breaks circle detection.
    - Camera should be at least ~2 feet away.
"""

import argparse
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as _mp_python
from mediapipe.tasks.python import vision as _mp_vision

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = Path(__file__).parent / "face_landmarker.task"


def _ensure_model():
    if not _MODEL_PATH.exists():
        print("Downloading MediaPipe face landmark model (~6 MB)…", file=sys.stderr)
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


PENNY_DIAMETER_MM = 19.05

# MediaPipe FaceLandmarker iris landmark indices.
# Each iris is described by 4 points around its perimeter; the center is
# the mean of those 4. Indices come from MediaPipe's iris model.
LEFT_IRIS_IDX = [474, 475, 476, 477]
RIGHT_IRIS_IDX = [469, 470, 471, 472]


def detect_penny(image_bgr, roi=None):
    """
    Find the penny and return (center_x, center_y, radius_px) in full-image
    coordinates, or None if not found.

    If roi=(x1, y1, x2, y2) is given, only searches within that crop.
    Radius bounds are always computed from the full image so they stay
    sensible regardless of crop size.
    """
    h_full, w_full = image_bgr.shape[:2]
    min_radius = int(min(h_full, w_full) * 0.02)
    max_radius = int(min(h_full, w_full) * 0.15)

    if roi is not None:
        x1, y1, x2, y2 = roi
        search_bgr = image_bgr[y1:y2, x1:x2]
        ox, oy = x1, y1
    else:
        search_bgr = image_bgr
        ox, oy = 0, 0

    gray = cv2.cvtColor(search_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.medianBlur(gray, 5)
    sh, sw = gray.shape

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=int(min(sh, sw) * 0.1),
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )

    if circles is None:
        return None

    circles = np.round(circles[0, :]).astype(int)
    hsv = cv2.cvtColor(search_bgr, cv2.COLOR_BGR2HSV)

    best = None
    best_score = -1.0
    for (cx, cy, r) in circles:
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(mask, (cx, cy), max(1, int(r * 0.7)), 255, -1)
        mean_hsv = cv2.mean(hsv, mask=mask)[:3]
        h_val, s_val, v_val = mean_hsv

        hue_score = max(0.0, 1.0 - abs(h_val - 12) / 20.0)
        sat_score = min(1.0, s_val / 80.0)
        val_score = 1.0 - abs(v_val - 130) / 130.0

        score = hue_score * 0.6 + sat_score * 0.25 + val_score * 0.15
        if score > best_score:
            best_score = score
            best = (cx + ox, cy + oy, r)

    if best_score < 0.3:
        return None

    return best


def detect_iris_centers(image_bgr):
    """
    Run MediaPipe FaceLandmarker with iris refinement and return
    (left_iris_xy, right_iris_xy) as (x, y) tuples in pixel coordinates.

    "Left" and "right" are from the subject's perspective.

    Returns (None, None) if no face is detected.
    """
    _ensure_model()
    h, w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    options = _mp_vision.FaceLandmarkerOptions(
        base_options=_mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH)),
        num_faces=1,
    )
    with _mp_vision.FaceLandmarker.create_from_options(options) as landmarker:
        results = landmarker.detect(mp_image)

    if not results.face_landmarks:
        return None, None

    landmarks = results.face_landmarks[0]

    def iris_center(indices):
        xs = [landmarks[i].x * w for i in indices]
        ys = [landmarks[i].y * h for i in indices]
        return (sum(xs) / len(xs), sum(ys) / len(ys))

    left_iris = iris_center(LEFT_IRIS_IDX)
    right_iris = iris_center(RIGHT_IRIS_IDX)
    return left_iris, right_iris


def _penny_roi(left_iris, right_iris, image_shape):
    """
    Build a search ROI for the penny below the eye line.

    The penny is held on the cheek under one eye, so we search:
      - horizontally: spanning from outside the left iris to outside the right,
        with a half-eye-span of padding on each side
      - vertically: from the iris line downward by ~1.5× the eye span
    """
    h, w = image_shape[:2]
    ix_l = min(left_iris[0], right_iris[0])
    ix_r = max(left_iris[0], right_iris[0])
    iy   = max(left_iris[1], right_iris[1])   # bottom of the two irises
    eye_span = ix_r - ix_l
    pad = eye_span * 0.5

    x1 = max(0,  int(ix_l - pad))
    x2 = min(w,  int(ix_r + pad))
    y1 = max(0,  int(iy))
    y2 = min(h,  int(iy + eye_span * 1.5))
    return (x1, y1, x2, y2)


def estimate_pd(image_path, debug=False):
    """
    Main entry point. Returns a dict with the estimate and intermediate values,
    or raises ValueError if detection fails.
    """
    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError(f"Could not read image: {image_path}")

    # 1. Find the irises first so we can constrain the penny search.
    left_iris, right_iris = detect_iris_centers(image_bgr)
    if left_iris is None:
        raise ValueError(
            "Could not detect a face / irises in the image. Make sure the "
            "subject is facing the camera with eyes open."
        )

    # 2. Find the penny below the eye line; fall back to full image if needed.
    roi = _penny_roi(left_iris, right_iris, image_bgr.shape)
    penny = detect_penny(image_bgr, roi=roi)
    if penny is None:
        penny = detect_penny(image_bgr)
    if penny is None:
        raise ValueError(
            "Could not find a penny in the image. Hold the penny flat against "
            "your cheekbone directly below one eye, face the camera straight "
            "on, and make sure the lighting is even with no glare on the penny."
        )
    cx, cy, r_px = penny
    penny_diameter_px = 2 * r_px

    # 3. Compute PD in pixels, then convert to mm using the penny scale.
    dx = left_iris[0] - right_iris[0]
    dy = left_iris[1] - right_iris[1]
    pd_pixels = (dx * dx + dy * dy) ** 0.5

    mm_per_pixel = PENNY_DIAMETER_MM / penny_diameter_px
    pd_mm = pd_pixels * mm_per_pixel

    result = {
        "pd_mm": pd_mm,
        "pd_pixels": pd_pixels,
        "penny_diameter_pixels": penny_diameter_px,
        "mm_per_pixel": mm_per_pixel,
        "penny_center": (cx, cy),
        "penny_radius_px": r_px,
        "left_iris": left_iris,
        "right_iris": right_iris,
    }

    if debug:
        annotated = image_bgr.copy()
        # Draw the penny.
        cv2.circle(annotated, (cx, cy), r_px, (0, 255, 0), 3)
        cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), 3)
        # Draw the iris centers and the line between them.
        li = (int(left_iris[0]), int(left_iris[1]))
        ri = (int(right_iris[0]), int(right_iris[1]))
        cv2.circle(annotated, li, 4, (255, 0, 255), -1)
        cv2.circle(annotated, ri, 4, (255, 0, 255), -1)
        cv2.line(annotated, li, ri, (255, 255, 0), 2)
        # Show the penny search ROI.
        x1, y1, x2, y2 = roi
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
        # Caption with the result.
        label = f"PD = {pd_mm:.1f} mm"
        cv2.putText(
            annotated, label, (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3
        )
        debug_path = Path(image_path).with_name(
            Path(image_path).stem + "_debug.jpg"
        )
        cv2.imwrite(str(debug_path), annotated)
        result["debug_image"] = str(debug_path)

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Estimate pupillary distance from a face photo with a penny."
    )
    parser.add_argument("image", help="Path to a face photo containing a penny.")
    parser.add_argument(
        "--debug", action="store_true",
        help="Save an annotated image showing detections."
    )
    args = parser.parse_args()

    try:
        result = estimate_pd(args.image, debug=args.debug)
    except ValueError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Estimated PD: {result['pd_mm']:.1f} mm")
    print()
    print("Details:")
    print(f"  Pupil distance in pixels:  {result['pd_pixels']:.1f}")
    print(f"  Penny diameter in pixels:  {result['penny_diameter_pixels']}")
    print(f"  Scale (mm per pixel):      {result['mm_per_pixel']:.4f}")
    if "debug_image" in result:
        print(f"  Debug image saved to:      {result['debug_image']}")

    # Sanity check. Adult PDs are roughly 54-74 mm. Flag anything outside that.
    if not 50 <= result["pd_mm"] <= 80:
        print()
        print(
            "WARNING: The estimate is outside the typical adult range "
            "(54-74 mm). Detection may have failed — try retaking the photo "
            "with the penny held flat against your cheekbone directly below "
            "one eye."
        )


if __name__ == "__main__":
    main()
