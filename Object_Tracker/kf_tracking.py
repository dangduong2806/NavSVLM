"""Video adaptation of KF_WAD_json.ipynb's tracker, without FilterPy.

Retains the notebook's seven-state Kalman model, IoU/Hungarian association,
HSV + distance + Mahalanobis recovery, and ORB/RANSAC camera compensation.
Positions are pixels and velocities are pixels/second. Only observations from
the current frame are returned; lost tracks survive internally for max_age.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]  # pixel xyxy
    label: str
    confidence: float

    def clipped(self, width, height):
        box = np.asarray(self.bbox, dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError("Detection bbox must contain four finite pixel coordinates")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Detection confidence must be in [0, 1]")
        box = np.clip(box, 0, [width, height, width, height])
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return Detection(tuple(box), self.label, float(self.confidence))


def convert_bbox(bbox):
    x1, y1, x2, y2 = bbox
    w, h = x2 - x1, y2 - y1
    return np.array([(x1 + x2) / 2, (y1 + y2) / 2, w * h, w / h])


def get_box_coords(state):
    cx, cy, area, ratio = state[:4]
    w = math.sqrt(max(area, 1e-6) * max(ratio, 1e-6))
    h = max(area, 1e-6) / w
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


def calculate_iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def compute_color_hist(image, bbox):
    height, width = image.shape[:2]
    x1, y1, x2, y2 = np.clip(bbox, 0, [width, height, width, height]).astype(int)
    crop = image[y1:y2, x1:x2]
    if not crop.size:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [18, 20], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)


class CameraMotionEstimator:
    """Estimate previous -> current image motion using background ORB features.

    Identity is returned when estimation fails; `valid` distinguishes that
    fallback from an estimated stationary camera. Foreground boxes are masked.
    """

    def __init__(self):
        self.detector = cv2.ORB_create(nfeatures=1000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev_kp = None
        self.prev_des = None
        self.valid = False

    def estimate(self, frame, detections):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = np.full(gray.shape, 255, np.uint8)
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            mask[y1:y2, x1:x2] = 0
        kp, des = self.detector.detectAndCompute(gray, mask)
        matrix = np.eye(3)
        self.valid = False
        if self.prev_des is not None and des is not None:
            matches = sorted(self.matcher.match(self.prev_des, des), key=lambda m: m.distance)
            matches = [m for m in matches[:300] if m.distance <= 64]
            if len(matches) >= 10:
                src = np.float32([self.prev_kp[m.queryIdx].pt for m in matches])
                dst = np.float32([kp[m.trainIdx].pt for m in matches])
                affine, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
                if affine is not None and np.isfinite(affine).all() and inliers is not None:
                    scale = math.sqrt(abs(np.linalg.det(affine[:, :2])))
                    if inliers.sum() >= 6 and inliers.mean() >= 0.4 and 0.5 <= scale <= 2:
                        matrix[:2] = affine
                        self.valid = True
        self.prev_kp, self.prev_des = kp, des
        return matrix


class Track:
    def __init__(self, track_id, detection, frame, timestamp):
        self.id = track_id
        self.detection = detection
        self.x = np.zeros(7)  # cx, cy, area, aspect, vx, vy, area_velocity
        self.x[:4] = convert_bbox(detection.bbox)
        self.P = np.diag([10., 10., 10., 10., 10000., 10000., 10000.])
        self.R = np.diag([1., 1., 10., 10.])
        self.hist = compute_color_hist(frame, detection.bbox)
        self.hits = 1
        self.missed = 0
        self.last_seen = timestamp
        self.camera_since_seen = np.eye(3)
        self.compensation_valid = False
        self._camera_valid_since_seen = True
        self.observed_velocity = np.zeros(2)
        self.compensated_velocity = np.zeros(2)
        self.height_rate = None

    def predict(self, dt, camera, camera_valid):
        # Transform the camera-independent velocity and its covariance as well
        # as the center. Area scales with the determinant of the affine map.
        area_scale = abs(np.linalg.det(camera[:2, :2]))
        transform = np.eye(7)
        transform[:2, :2] = camera[:2, :2]
        transform[4:6, 4:6] = camera[:2, :2]
        transform[2, 2] = transform[6, 6] = area_scale
        self.x = transform @ self.x
        self.x[:2] += camera[:2, 2]
        self.P = transform @ self.P @ transform.T
        self.camera_since_seen = camera @ self.camera_since_seen
        self._camera_valid_since_seen &= camera_valid
        if self.x[2] + dt * self.x[6] <= 0:
            self.x[6] = 0
        transition = np.eye(7)
        transition[0, 4] = transition[1, 5] = transition[2, 6] = dt
        self.x = transition @ self.x
        self.P = transition @ self.P @ transition.T + np.diag([1, 1, 1, .01, 1, 1, .01]) * dt
        self.missed += 1

    def update(self, detection, frame, timestamp):
        dt = timestamp - self.last_seen
        old = convert_bbox(self.detection.bbox)
        measurement = convert_bbox(detection.bbox)
        self.observed_velocity = (measurement[:2] - old[:2]) / dt
        warped_center = (self.camera_since_seen @ np.r_[old[:2], 1])[:2]
        self.compensated_velocity = (measurement[:2] - warped_center) / dt
        self.compensation_valid = self._camera_valid_since_seen
        old_height = self.detection.bbox[3] - self.detection.bbox[1]
        self.height_rate = (detection.bbox[3] - detection.bbox[1] - old_height) / dt
        # H selects the first four state elements. Joseph form preserves a
        # positive semidefinite covariance under numerical round-off.
        innovation_cov = self.P[:4, :4] + self.R
        gain = np.linalg.solve(innovation_cov, self.P[:4, :]).T
        self.x += gain @ (measurement - self.x[:4])
        residual = np.eye(7)
        residual[:, :4] -= gain
        self.P = residual @ self.P @ residual.T + gain @ self.R @ gain.T
        self.x[2:4] = np.maximum(self.x[2:4], 1e-6)
        hist = compute_color_hist(frame, detection.bbox)
        if hist is not None:
            self.hist = hist if self.hist is None else .7 * self.hist + .3 * hist
            cv2.normalize(self.hist, self.hist, 0, 1, cv2.NORM_MINMAX)
        self.detection = detection
        self.last_seen = timestamp
        self.camera_since_seen = np.eye(3)
        self._camera_valid_since_seen = True
        self.hits += 1
        self.missed = 0


def associate_object(detections, trackers, image, iou_threshold):
    """Two-stage matching adapted from the notebook; gate before assignment."""
    def assign(cost, limit):
        if not cost.size:
            return []
        rows, cols = linear_sum_assignment(cost)
        return [(int(r), int(c)) for r, c in zip(rows, cols) if cost[r, c] < limit]

    cost = np.full((len(trackers), len(detections)), 1e6)
    for t, track in enumerate(trackers):
        for d, det in enumerate(detections):
            if track.detection.label == det.label:
                iou = calculate_iou(get_box_coords(track.x), det.bbox)
                if iou >= iou_threshold:
                    cost[t, d] = 1 - iou
    matches = assign(cost, 1e5)
    used_t, used_d = {t for t, _ in matches}, {d for _, d in matches}
    remaining_t = [t for t in range(len(trackers)) if t not in used_t]
    remaining_d = [d for d in range(len(detections)) if d not in used_d]
    cost = np.full((len(remaining_t), len(remaining_d)), 1e6)
    histograms = {d: compute_color_hist(image, detections[d].bbox) for d in remaining_d}
    for i, t in enumerate(remaining_t):
        track = trackers[t]
        for j, d in enumerate(remaining_d):
            det = detections[d]
            if track.detection.label != det.label or track.hist is None or histograms[d] is None:
                continue
            delta = convert_bbox(det.bbox)[:2] - track.x[:2]
            color = cv2.compareHist(track.hist, histograms[d], cv2.HISTCMP_BHATTACHARYYA)
            distance = np.linalg.norm(delta) / (det.bbox[3] - det.bbox[1])
            covariance = track.P[:2, :2] + track.R[:2, :2]
            maha = math.sqrt(max(0, float(delta @ np.linalg.solve(covariance, delta))))
            if color <= .4 and distance <= 3 and maha <= 3:
                cost[i, j] = .7 * color + .2 * distance / 3 + .1 * maha / 3
    matches += [(remaining_t[i], remaining_d[j]) for i, j in assign(cost, .5)]
    used_d = {d for _, d in matches}
    return matches, [d for d in range(len(detections)) if d not in used_d]


class MultiObjectTracker:
    def __init__(self, max_age=30, iou_threshold=.2):
        self.max_age = max_age
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.next_id = 1

    def update(self, detections, frame, timestamp, dt, camera, camera_valid):
        for track in self.tracks:
            track.predict(dt, camera, camera_valid)
        matches, new_detections = associate_object(detections, self.tracks, frame, self.iou_threshold)
        observed = []
        for t, d in matches:
            track = self.tracks[t]
            track.update(detections[d], frame, timestamp)
            observed.append(track)
        for d in new_detections:
            track = Track(self.next_id, detections[d], frame, timestamp)
            self.next_id += 1
            self.tracks.append(track)
            observed.append(track)
        self.tracks = [track for track in self.tracks if track.missed <= self.max_age]
        return sorted(observed, key=lambda track: track.id)
