"""Video -> tracking -> Hazard Assessment -> Risk Decision & Event Triggering.

Run from the repository root (use the project's Python environment)::

    python Object_Tracker/Detect_danger_v1.py --video input.mp4 --save-video
    python -m Object_Tracker.Detect_danger_v1 --video input.mp4 --device cpu

Default detector: the existing .model_cache/yolo11n.pt; override with --weights.
Dependencies: numpy, scipy, opencv-python, ultralytics (no FilterPy required).
No LLM or vision encoder is loaded. YOLO is imported only for live detection.

Outputs, under Object_Tracker/outputs/<video-stem>/ by default:
  frames.jsonl: one record per decoded frame, including empty frames.
    H_t: track_id, danger_score (= S_danger), E, P, TTC, and diagnostics.
    E_t: track_id, risk_level (= L_i), new_high_event (= e_i), timestamp_s,
         high_trigger (= a_high). track_confirmed in H_t is q_track.
    global_risk: danger_score_max (= S_max), risk_level (= L_t), risk_label.
  events.jsonl: only rising-edge High events, enriched with hazard details.
  run_config.json: effective parameters, source, frame rate, and units.
  annotated.mp4: optional corridor, boxes, scores, risk levels and event marks.

Parameters not specified numerically in the two design documents are tunable
defaults, not calibrated thresholds. Use --config path.json with any subset of
DangerConfig fields, e.g. {"theta_M": 0.35, "theta_H": 0.65, "theta_E": 0.85}.
The score is the proposed heuristic in Hazard_Assessment.md, not a calibrated
collision probability. TTC follows raw bbox expansion, including camera zoom.

Programmatic use: DangerPipeline.process_frame(BGR_uint8, timestamp_s,
detections=[Detection(pixel_xyxy, label, confidence), ...]). Call reset() between
videos. All current detections, including tentative tracks, are scored. Track
confirmation uses min_hits observations; missing tracks are retained only for
association, not emitted as current hazards. Missing observations reset the
High edge state. Motion/TTC after reacquisition use actual time since last seen.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, fields
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np

if __package__:
    from .kf_tracking import CameraMotionEstimator, Detection, MultiObjectTracker
else:
    from kf_tracking import CameraMotionEstimator, Detection, MultiObjectTracker


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RISK_NAMES = ("Low", "Medium", "High")
CLOCK_POSITIONS = ("10 o'clock", "11 o'clock", "12 o'clock", "1 o'clock", "2 o'clock")


@dataclass(frozen=True)
class DangerConfig:
    v_h: float = 0.45
    corridor_center: float = 0.5
    omega_top: float = 0.15
    omega_bottom: float = 0.65
    eta: float = 0.2
    prediction_seconds: tuple[float, ...] = (0.5, 1.0)
    tau_0: float = 2.0
    v_ref: float = 0.1  # frame diagonals/second
    rho: float = 0.5
    theta_M: float = 0.35
    theta_H: float = 0.65
    theta_E: float = 0.85
    theta_conf: float = 0.8
    min_hits: int = 3
    max_age: int = 30  # decoded frames without a matching detection
    iou_threshold: float = 0.2
    fov_deg: float = 90.0
    camera_compensation: bool = True

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if field.name not in ("prediction_seconds", "camera_compensation"):
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"{field.name} must be a finite number")
        if not isinstance(self.camera_compensation, bool):
            raise ValueError("camera_compensation must be true or false")
        if not 0 <= self.v_h < 1:
            raise ValueError("v_h must be in [0, 1)")
        if not 0 < self.omega_top <= self.omega_bottom <= 1:
            raise ValueError("Require 0 < omega_top <= omega_bottom <= 1")
        if not self.omega_bottom / 2 <= self.corridor_center <= 1 - self.omega_bottom / 2:
            raise ValueError("The entire corridor must lie within the image")
        if not 0 < self.eta <= 1 or not 0 <= self.rho <= 1:
            raise ValueError("Require 0 < eta <= 1 and 0 <= rho <= 1")
        if self.tau_0 <= 0 or self.v_ref <= 0:
            raise ValueError("tau_0 and v_ref must be positive")
        if not isinstance(self.prediction_seconds, (tuple, list)) or not self.prediction_seconds:
            raise ValueError("prediction_seconds must be a nonempty list of positive seconds")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0
               for t in self.prediction_seconds):
            raise ValueError("prediction_seconds must contain finite positive seconds")
        object.__setattr__(self, "prediction_seconds", tuple(self.prediction_seconds))
        if not 0 < self.theta_M < self.theta_H < 1 or not self.theta_H <= self.theta_E <= 1:
            raise ValueError("Require 0 < theta_M < theta_H < 1 and theta_H <= theta_E <= 1")
        if not 0 <= self.theta_conf <= 1 or not 0 < self.iou_threshold <= 1:
            raise ValueError("Require theta_conf in [0, 1] and iou_threshold in (0, 1]")
        if not isinstance(self.min_hits, int) or self.min_hits < 1:
            raise ValueError("min_hits must be a positive integer")
        if not isinstance(self.max_age, int) or self.max_age < 0:
            raise ValueError("max_age must be a nonnegative integer")
        if not 0 < self.fov_deg < 180:
            raise ValueError("fov_deg must be between 0 and 180 degrees")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Config must be a JSON object")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
        return cls(**data)


def corridor_polygon(config):
    center = config.corridor_center
    return np.array([
        [center - config.omega_top / 2, config.v_h],
        [center + config.omega_top / 2, config.v_h],
        [center + config.omega_bottom / 2, 1.0],
        [center - config.omega_bottom / 2, 1.0],
    ], dtype=np.float32)


def foot_overlap(foot, corridor):
    """Exact convex-polygon intersection, divided by the full foot area.

    Predicted feet may leave the image: never clip them before dividing, as
    that would artificially inflate future corridor overlap.
    """
    x1, y1, x2, y2 = foot
    area = (x2 - x1) * (y2 - y1)
    if area <= 0:
        return 0.0
    rectangle = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    intersection, _ = cv2.intersectConvexConvex(rectangle, corridor)
    return float(np.clip(intersection / (area + 1e-9), 0, 1))


class HazardAssessor:
    def __init__(self, config):
        self.config = config
        self.corridor = corridor_polygon(config)

    def assess(self, bbox, observed_velocity=(0., 0.), speed=0., height_rate=None):
        """Normalized xyxy, (width/s, height/s), diagonals/s, height/s.

        Missing/non-expanding bbox history produces TTC=None and T=0.
        """
        config = self.config
        x1, y1, x2, y2 = bbox
        height = y2 - y1
        foot = np.array([x1, y2 - config.eta * height, x2, y2])
        velocity = np.tile(observed_velocity, 2)
        current = foot_overlap(foot, self.corridor)
        future = max(foot_overlap(foot + seconds * velocity, self.corridor)
                     for seconds in config.prediction_seconds)
        relevance = max(current, future)
        proximity = float(np.clip((y2 - config.v_h) / (1 - config.v_h), 0, 1))
        ttc = height / height_rate if height_rate is not None and height_rate > 0 else None
        if ttc is not None and (not math.isfinite(ttc) or ttc <= 0):
            ttc = None
        ttc_score = math.exp(-ttc / config.tau_0) if ttc is not None else 0.0
        motion_score = float(np.clip(speed / config.v_ref, 0, 1))
        score = relevance * (1 - (1 - proximity) * (1 - ttc_score) * (1 - config.rho * motion_score))
        return {"danger_score": float(np.clip(score, 0, 1)), "E": relevance,
                "P": proximity, "TTC": ttc, "C_now": current, "C_future": future,
                "T": ttc_score, "V": motion_score}


class RiskDecision:
    def __init__(self, config):
        self.config = config
        self.previous_high = {}

    def evaluate(self, hazards, timestamp_s):
        config = self.config
        decisions = []
        current_high = {}
        for hazard in hazards:
            track_id = hazard["track_id"]
            score = hazard["danger_score"]
            level = 2 if score >= config.theta_H else 1 if score >= config.theta_M else 0
            high = ((score >= config.theta_H and hazard["track_confirmed"])
                    or (score >= config.theta_E and hazard["confidence"] >= config.theta_conf))
            high = bool(high)
            new_event = high and not self.previous_high.get(track_id, False)
            decisions.append({"track_id": track_id, "risk_level": level,
                              "risk_label": RISK_NAMES[level], "high_trigger": int(high),
                              "new_high_event": int(new_event), "timestamp_s": timestamp_s})
            current_high[track_id] = high
        # Absent objects have no current High decision. This also bounds memory.
        self.previous_high = current_high
        maximum = max((item["danger_score"] for item in hazards), default=0.0)
        global_level = 2 if any(current_high.values()) else 1 if maximum >= config.theta_M else 0
        return decisions, {"danger_score_max": maximum, "risk_level": global_level,
                           "risk_label": RISK_NAMES[global_level]}


class YOLODetector:
    def __init__(self, weights, confidence=.25, device=None, imgsz=640):
        weights = Path(weights).expanduser().resolve()
        if not weights.is_file():
            raise FileNotFoundError(f"Detector weights not found: {weights}. Supply --weights path/to/model.pt")
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError("Detector confidence must be in [0, 1]")
        if imgsz < 32:
            raise ValueError("imgsz must be at least 32")
        # Ultralytics tests the parent for writability before creating its own
        # subdirectory, so the requested parent must already exist.
        config_dir = HERE / "outputs" / "ultralytics"
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from ultralytics import YOLO
        self.model = YOLO(str(weights))
        self.confidence, self.device, self.imgsz = confidence, device, imgsz

    def __call__(self, frame):
        result = self.model.predict(frame, conf=self.confidence, device=self.device,
                                    imgsz=self.imgsz, verbose=False)[0]
        if result.boxes is None:
            return []
        return [Detection(tuple(box), result.names[int(label)], float(confidence))
                for box, label, confidence in zip(result.boxes.xyxy.cpu().tolist(),
                                                  result.boxes.cls.cpu().tolist(),
                                                  result.boxes.conf.cpu().tolist())]


class DangerPipeline:
    def __init__(self, config=None, detector=None):
        self.config = config or DangerConfig()
        self.detector = detector
        self.assessor = HazardAssessor(self.config)
        self.reset()

    def reset(self):
        self.tracker = MultiObjectTracker(self.config.max_age, self.config.iou_threshold)
        self.camera = CameraMotionEstimator()
        self.risk = RiskDecision(self.config)
        self.last_timestamp = None
        self.frame_id = 0
        self.frame_shape = None

    def process_frame(self, frame, timestamp_s, detections=None):
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError("frame must be a nonempty uint8 BGR image")
        timestamp_s = float(timestamp_s)
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self.last_timestamp is not None and timestamp_s <= self.last_timestamp:
            raise ValueError("Frame timestamps must be strictly increasing")
        if self.frame_shape is not None and frame.shape != self.frame_shape:
            raise ValueError("Frame dimensions changed; call reset() before a new stream")
        height, width = frame.shape[:2]
        if detections is None:
            if self.detector is None:
                raise ValueError("Supply a detector or pass detections explicitly")
            detections = self.detector(frame)
        valid_detections = []
        for detection in detections:
            clipped = detection.clipped(width, height)
            if clipped is not None:
                valid_detections.append(clipped)
        camera = self.camera.estimate(frame, valid_detections) if self.config.camera_compensation else np.eye(3)
        dt = timestamp_s - self.last_timestamp if self.last_timestamp is not None else 0.0
        tracks = self.tracker.update(valid_detections, frame, timestamp_s, dt, camera, self.camera.valid)
        diagonal = math.hypot(width, height)
        hazards = []
        for track in tracks:
            detection = track.detection
            bbox = np.asarray(detection.bbox) / [width, height, width, height]
            velocity = track.observed_velocity / [width, height]
            speed = float(np.linalg.norm(track.compensated_velocity) / diagonal)
            rate = track.height_rate / height if track.height_rate is not None else None
            hazard = self.assessor.assess(bbox, velocity, speed, rate)
            focal = (width / 2) / math.tan(math.radians(self.config.fov_deg / 2))
            azimuth = math.degrees(math.atan2((detection.bbox[0] + detection.bbox[2]) / 2 - width / 2, focal))
            clock = CLOCK_POSITIONS[sum(azimuth > edge for edge in (-30, -10, 10, 30))]
            hazard.update(track_id=track.id, label=detection.label, confidence=detection.confidence,
                          boxs=bbox.tolist(), track_confirmed=int(track.hits >= self.config.min_hits),
                          track_hits=track.hits, observed_velocity=velocity.tolist(),
                          compensated_velocity=(track.compensated_velocity / [width, height]).tolist(),
                          speed=speed, speed_percent=100 * speed,
                          motion_valid=track.hits > 1, camera_compensation_valid=track.compensation_valid,
                          height_rate=rate, clock_position=clock, azimuth_deg=azimuth)
            hazards.append(hazard)
        decisions, global_risk = self.risk.evaluate(hazards, timestamp_s)
        result = {"frame_id": self.frame_id, "timestamp_s": timestamp_s,
                  "image_width": width, "image_height": height,
                  "camera_motion": {"matrix": camera.tolist(), "valid": self.camera.valid},
                  "H_t": hazards, "E_t": decisions, "global_risk": global_risk}
        self.last_timestamp = timestamp_s
        self.frame_shape = frame.shape
        self.frame_id += 1
        return result


def annotate_frame(frame, result, config):
    image = frame.copy()
    height, width = frame.shape[:2]
    polygon = np.rint(corridor_polygon(config) * [width, height]).astype(np.int32)
    overlay = image.copy()
    cv2.fillConvexPoly(overlay, polygon, (255, 180, 0))
    image = cv2.addWeighted(overlay, .15, image, .85, 0)
    cv2.polylines(image, [polygon], True, (255, 180, 0), 2)
    decisions = {item["track_id"]: item for item in result["E_t"]}
    colors = ((0, 180, 0), (0, 180, 255), (0, 0, 255))
    for hazard in result["H_t"]:
        decision = decisions[hazard["track_id"]]
        color = colors[decision["risk_level"]]
        x1, y1, x2, y2 = np.rint(np.array(hazard["boxs"]) * [width, height, width, height]).astype(int)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text = f"#{hazard['track_id']} {hazard['label']} {hazard['danger_score']:.2f} {decision['risk_label']}"
        if decision["new_high_event"]:
            text += " NEW HIGH"
        elif not hazard["track_confirmed"]:
            text += " tentative"
        cv2.putText(image, text, (x1, max(45, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, .45, color, 1)
    text = f"{result['timestamp_s']:.2f}s  Global: {result['global_risk']['risk_label']}"
    cv2.putText(image, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 255, 255), 2)
    return image


def run_video(video, output_dir, pipeline, *, save_video=False, show=False, fps=None, max_frames=None):
    """Stream video and JSONL with bounded memory; timestamps are video time.

    Prefer decoder POS_MSEC when increasing, otherwise advance by 1/FPS.
    Explicit fps overrides decoder timestamps (useful for broken metadata).
    The annotated MP4 is constant-frame-rate even for variable-rate input.
    """
    video = Path(video).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("fps must be positive and finite")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames <= 0):
        raise ValueError("max_frames must be a positive integer")
    for name in ("frames.jsonl", "events.jsonl", "run_config.json", "annotated.mp4"):
        if video == output_dir / name:
            raise ValueError("Output path would overwrite the input video")
    cap = cv2.VideoCapture(str(video))
    writer = None
    count = event_count = 0
    pipeline.reset()
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video}")
        source_fps = fps if fps is not None else float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("Video has no valid FPS; supply --fps")
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"No decodable frames in video: {video}")
        output_dir.mkdir(parents=True, exist_ok=True)
        metadata = {"video": str(video), "fps": source_fps, "config": asdict(pipeline.config),
                    "timestamp_mode": "fps_override" if fps is not None else "decoder_with_fps_fallback",
                    "units": {"boxs": "normalized xyxy", "TTC": "seconds or null",
                              "observed_velocity": "widths/s, heights/s",
                              "compensated_velocity": "widths/s, heights/s",
                              "speed": "frame diagonals/s", "speed_percent": "100 * speed",
                              "height_rate": "frame heights/s"}}
        detector = pipeline.detector
        if isinstance(detector, YOLODetector):
            metadata["detector"] = {"weights": str(detector.model.ckpt_path),
                                    "confidence": detector.confidence, "imgsz": detector.imgsz,
                                    "device": detector.device}
        (output_dir / "run_config.json").write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        if save_video:
            writer = cv2.VideoWriter(str(output_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                     source_fps, (frame.shape[1], frame.shape[0]))
            if not writer.isOpened():
                raise RuntimeError("Cannot create annotated.mp4 with the mp4v codec")
        origin = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000
        if not math.isfinite(origin):
            origin = 0.0
        last_timestamp = 0.0
        with (output_dir / "frames.jsonl").open("w", encoding="utf-8") as frames_file, \
                (output_dir / "events.jsonl").open("w", encoding="utf-8") as events_file:
            while ok:
                decoder_time = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000 - origin
                if fps is not None or count == 0:
                    timestamp = count / source_fps
                else:
                    timestamp = decoder_time if math.isfinite(decoder_time) and decoder_time > last_timestamp else last_timestamp + 1 / source_fps
                result = pipeline.process_frame(frame, timestamp)
                frames_file.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                hazards = {item["track_id"]: item for item in result["H_t"]}
                for decision in result["E_t"]:
                    if decision["new_high_event"]:
                        event = {**hazards[decision["track_id"]], **decision, "frame_id": count}
                        events_file.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + "\n")
                        events_file.flush()
                        event_count += 1
                count += 1
                last_timestamp = timestamp
                if save_video or show:
                    annotated = annotate_frame(frame, result, pipeline.config)
                    if writer is not None:
                        writer.write(annotated)
                    if show:
                        cv2.imshow("NavSVLM danger assessment", annotated)
                        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                            break
                if count % 100 == 0:
                    print(f"Processed {count} frames; {event_count} High events", flush=True)
                if max_frames is not None and count >= max_frames:
                    break
                ok, frame = cap.read()
        return {"frames": count, "high_events": event_count, "output_dir": str(output_dir)}
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=ROOT / ".model_cache" / "yolo11n.pt")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--config", type=Path, help="JSON overrides for DangerConfig")
    parser.add_argument("--device", help="YOLO device, e.g. cpu or 0; automatic by default")
    parser.add_argument("--confidence", type=float, default=.25, help="Detection confidence cutoff")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--fps", type=float, help="Override frame rate and use frame_id/FPS timestamps")
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--show", action="store_true", help="Display frames; press Q or Escape to stop")
    args = parser.parse_args(argv)
    try:
        config = DangerConfig.from_json(args.config) if args.config else DangerConfig()
        detector = YOLODetector(args.weights, args.confidence, args.device, args.imgsz)
        pipeline = DangerPipeline(config, detector)
        output = args.output_dir or HERE / "outputs" / args.video.stem
        summary = run_video(args.video, output, pipeline, save_video=args.save_video,
                            show=args.show, fps=args.fps, max_frames=args.max_frames)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
