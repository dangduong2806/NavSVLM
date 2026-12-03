"""Deterministic checks: python -m unittest Object_Tracker.test_detect_danger -v"""
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from Object_Tracker.Detect_danger_v1 import (
    DangerConfig, DangerPipeline, Detection, HazardAssessor, RiskDecision,
    corridor_polygon, foot_overlap, run_video, semantic_panel,
)
from Object_Tracker.kf_tracking import CameraMotionEstimator
from Object_Tracker.satsc import fit_corridor


def sidewalk(frame):
    return np.ones(frame.shape[:2], dtype=np.uint8)


class HazardTests(unittest.TestCase):
    def setUp(self):
        self.config = DangerConfig(v_h=.5, omega_top=.4, omega_bottom=.4)
        self.assessor = HazardAssessor(self.config)

    def test_polygon_area_including_partial_and_out_of_image_feet(self):
        corridor = corridor_polygon(self.config)
        self.assertAlmostEqual(foot_overlap([.2, .7, .4, .9], corridor), .5, places=5)
        self.assertAlmostEqual(foot_overlap([.4, .9, .6, 1.1], corridor), .5, places=5)
        self.assertEqual(foot_overlap([.1, .1, .2, .2], corridor), 0)
        trapezoid = corridor_polygon(DangerConfig(v_h=.5, omega_top=.2, omega_bottom=.6))
        self.assertAlmostEqual(foot_overlap([0, .5, 1, 1], trapezoid), .4, places=5)

    def test_static_close_obstacle_is_dangerous_without_motion(self):
        hazard = self.assessor.assess([.4, .6, .6, .95])
        self.assertAlmostEqual(hazard["E"], 1, places=5)
        self.assertAlmostEqual(hazard["danger_score"], .9, places=5)
        self.assertIsNone(hazard["TTC"])
        self.assertEqual(hazard["T"], 0)

    def test_future_crossing_uses_observed_velocity_and_seconds(self):
        hazard = self.assessor.assess([.05, .6, .15, .8], (.4, 0))
        self.assertEqual(hazard["C_now"], 0)
        self.assertAlmostEqual(hazard["C_future"], 1, places=5)
        self.assertGreater(hazard["danger_score"], .59)
        outside = self.assessor.assess([.01, .6, .1, .8], (-.1, 0), speed=1)
        self.assertEqual(outside["danger_score"], 0)

    def test_expansion_ttc_and_fusion_match_document_equations(self):
        hazard = self.assessor.assess([.4, .4, .6, .8], speed=.05, height_rate=.1)
        self.assertAlmostEqual(hazard["TTC"], 4)
        self.assertAlmostEqual(hazard["T"], math.exp(-2))
        self.assertAlmostEqual(hazard["V"], .5)
        expected = hazard["E"] * (1 - (1 - .6) * (1 - math.exp(-2)) * (1 - .5 * .5))
        self.assertAlmostEqual(hazard["danger_score"], expected)
        for rate in (None, 0, -.1):
            self.assertIsNone(self.assessor.assess([.4, .4, .6, .8], height_rate=rate)["TTC"])

    def test_invalid_config_rejected(self):
        for values in ({"theta_M": .7}, {"theta_E": .5}, {"tau_0": 0},
                       {"v_ref": 0}, {"v_h": 1}, {"rho": 2}, {"eta": 0},
                       {"prediction_seconds": []}, {"prediction_seconds": [float("nan")]},
                       {"min_hits": 1.2}, {"max_age": -1}, {"corridor_center": .99}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                DangerConfig(**values)


def risk_hazard(track_id=1, score=.7, confirmed=True, confidence=.9):
    return {"track_id": track_id, "danger_score": score,
            "track_confirmed": int(confirmed), "confidence": confidence}


class RiskTests(unittest.TestCase):
    def test_thresholds_and_emergency_bypass(self):
        config = DangerConfig()
        for score, confirmed, confidence, level, high, global_level in (
            (.34, True, .9, 0, 0, 0),
            (config.theta_M, True, .9, 1, 0, 1),
            (config.theta_H, True, .2, 2, 1, 2),
            (config.theta_H, False, .99, 2, 0, 1),
            (config.theta_E, False, config.theta_conf, 2, 1, 2),
            (config.theta_E, False, .79, 2, 0, 1),
        ):
            with self.subTest(score=score, confirmed=confirmed, confidence=confidence):
                decisions, global_risk = RiskDecision(config).evaluate(
                    [risk_hazard(score=score, confirmed=confirmed, confidence=confidence)], 0)
                self.assertEqual(decisions[0]["risk_level"], level)
                self.assertEqual(decisions[0]["high_trigger"], high)
                self.assertEqual(decisions[0]["new_high_event"], high)
                self.assertEqual(global_risk["risk_level"], global_level)

    def test_edges_are_per_track_and_rearm_after_low_or_missing(self):
        risk = RiskDecision(DangerConfig())
        first, _ = risk.evaluate([risk_hazard()], 0)
        self.assertEqual(first[0]["new_high_event"], 1)
        second, _ = risk.evaluate([risk_hazard(), risk_hazard(track_id=2)], .1)
        self.assertEqual([item["new_high_event"] for item in second], [0, 1])
        risk.evaluate([risk_hazard(score=.1)], .2)
        again, _ = risk.evaluate([risk_hazard()], .3)
        self.assertEqual(again[0]["new_high_event"], 1)
        empty, global_risk = risk.evaluate([], .4)
        self.assertEqual(empty, [])
        self.assertEqual(global_risk["risk_level"], 0)
        self.assertEqual(global_risk["danger_score_max"], 0)
        self.assertEqual(risk.previous_high, {})
        again, _ = risk.evaluate([risk_hazard()], .5)
        self.assertEqual(again[0]["new_high_event"], 1)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((100, 200, 3), np.uint8)

    def test_new_emergency_detection_does_not_wait_for_confirmation(self):
        pipeline = DangerPipeline(DangerConfig(camera_compensation=False), segmenter=sidewalk)
        det = Detection((80, 50, 120, 99), "person", .95)
        first = pipeline.process_frame(self.frame, 0, [det])
        second = pipeline.process_frame(self.frame, .1, [det])
        third = pipeline.process_frame(self.frame, .2, [det])
        self.assertEqual(first["H_t"][0]["track_confirmed"], 0)
        self.assertEqual(first["E_t"][0]["new_high_event"], 1)
        self.assertEqual(second["E_t"][0]["new_high_event"], 0)
        self.assertEqual(third["H_t"][0]["track_confirmed"], 1)
        self.assertEqual(third["H_t"][0]["track_id"], first["H_t"][0]["track_id"])
        self.assertIsNone(first["H_t"][0]["TTC"])
        json.dumps(third, allow_nan=False)

    def test_camera_pan_keeps_raw_velocity_but_removes_motion_score(self):
        pipeline = DangerPipeline(segmenter=sidewalk)
        pipeline.process_frame(self.frame, 0, [Detection((60, 40, 100, 80), "person", .9)])
        camera = np.eye(3)
        camera[0, 2] = 10
        pipeline.camera.valid = True
        with patch.object(pipeline.camera, "estimate", return_value=camera):
            result = pipeline.process_frame(self.frame, .5, [Detection((70, 40, 110, 80), "person", .9)])
        hazard = result["H_t"][0]
        self.assertEqual(hazard["track_id"], 1)
        self.assertAlmostEqual(hazard["observed_velocity"][0], .1)
        self.assertAlmostEqual(hazard["speed"], 0)
        self.assertEqual(hazard["V"], 0)
        self.assertTrue(hazard["camera_compensation_valid"])

    def test_ttc_uses_elapsed_video_time_including_missing_observations(self):
        pipeline = DangerPipeline(DangerConfig(camera_compensation=False), segmenter=sidewalk)
        pipeline.process_frame(self.frame, 0, [Detection((80, 50, 120, 80), "person", .9)])
        empty = pipeline.process_frame(self.frame, .5, [])
        self.assertEqual(empty["H_t"], [])
        result = pipeline.process_frame(self.frame, 1, [Detection((80, 40, 120, 80), "person", .9)])
        hazard = result["H_t"][0]
        self.assertEqual(hazard["track_id"], 1)
        self.assertAlmostEqual(hazard["TTC"], 4)
        self.assertAlmostEqual(hazard["height_rate"], .1)

    def test_tracking_expiry_and_class_gating(self):
        pipeline = DangerPipeline(DangerConfig(max_age=0, camera_compensation=False), segmenter=sidewalk)
        box = (80, 40, 120, 80)
        pipeline.process_frame(self.frame, 0, [Detection(box, "person", .9)])
        result = pipeline.process_frame(self.frame, .1, [Detection(box, "car", .9)])
        self.assertEqual(result["H_t"][0]["track_id"], 2)
        pipeline.process_frame(self.frame, .2, [])
        self.assertEqual(pipeline.tracker.tracks, [])
        result = pipeline.process_frame(self.frame, .3, [Detection(box, "car", .9)])
        self.assertEqual(result["H_t"][0]["track_id"], 3)

    def test_input_validation_and_reset(self):
        pipeline = DangerPipeline(segmenter=sidewalk)
        result = pipeline.process_frame(self.frame, 0, [Detection((-10, 0, -1, 10), "person", .9)])
        self.assertEqual(result["H_t"], [])
        for timestamp in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                pipeline.process_frame(self.frame, timestamp, [])
        with self.assertRaises(ValueError):
            pipeline.process_frame(self.frame[:50], .1, [])
        pipeline.reset()
        self.assertEqual(pipeline.process_frame(self.frame[:50], 0, [])["frame_id"], 0)

    def test_textureless_camera_frames_fall_back_without_crashing(self):
        camera = CameraMotionEstimator()
        for _ in range(3):
            np.testing.assert_array_equal(camera.estimate(self.frame, []), np.eye(3))
            self.assertFalse(camera.valid)

    def test_video_outputs_have_all_frames_and_only_rising_edge_events(self):
        # Keep even temporary artifacts inside Object_Tracker as requested.
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root = Path(temp)
            video = root / "input.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (200, 100))
            self.assertTrue(writer.isOpened())
            for _ in range(4):
                writer.write(self.frame)
            writer.release()
            sequence = iter([
                [Detection((80, 50, 120, 99), "person", .95)],
                [Detection((80, 50, 120, 99), "person", .95)], [],
                [Detection((80, 50, 120, 99), "person", .95)],
            ])
            pipeline = DangerPipeline(detector=lambda frame: next(sequence), segmenter=sidewalk)
            summary = run_video(video, root / "results", pipeline, save_video=True, fps=10)
            frames = [json.loads(line) for line in (root / "results/frames.jsonl").read_text().splitlines()]
            events = [json.loads(line) for line in (root / "results/events.jsonl").read_text().splitlines()]
            self.assertEqual(summary["frames"], 4)
            self.assertEqual(summary["high_events"], 2)
            self.assertEqual([item["timestamp_s"] for item in frames], [0, .1, .2, .3])
            self.assertEqual([event["frame_id"] for event in events], [0, 3])
            self.assertEqual(frames[2]["H_t"], [])
            capture = cv2.VideoCapture(str(root / "results/annotated.mp4"))
            self.assertTrue(capture.isOpened())
            self.assertEqual(int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            ok, rendered = capture.read()
            self.assertTrue(ok)
            self.assertEqual(rendered.shape[:2], (100, 400))
            # The injected sidewalk mask fills the right half, even on empty frames.
            np.testing.assert_allclose(rendered[75, 300], [232, 35, 244], atol=9)
            capture.release()


class SatscTests(unittest.TestCase):
    def test_segmentation_panel_distinguishes_road_sidewalk_and_ignore(self):
        labels = np.full((80, 180), 255, dtype=np.uint8)
        labels[:, :60] = 0
        labels[:, 60:120] = 1
        panel = semantic_panel(labels)
        np.testing.assert_array_equal(panel[-1, [30, 90, 150]],
                                      [[128, 64, 128], [232, 35, 244], [0, 0, 0]])

    def setUp(self):
        self.config = DangerConfig(v_h=.5)
        self.labels = np.zeros((100, 100), np.uint8)
        self.labels[50:, 40:71] = 1
        self.labels[50:, :30] = 1  # larger than the seed, disconnected

    def test_nearest_ties_touch_and_exact_mask(self):
        boxes = {1: [.2, .5, .4, .8], 2: [.6, .4, .8, .8], 3: [.8, .7, .9, .99]}
        corridor = fit_corridor(self.labels, boxes, self.config)
        self.assertTrue(corridor.valid)
        self.assertEqual(corridor.limiting_ids, (1, 2))
        self.assertTrue(corridor.contact(boxes[1])[0])  # zero-length contact
        record = corridor.record()
        np.testing.assert_allclose(record["vertices"], [[.4, 1], [.7, 1], [.7, .8], [.4, .8]])
        self.assertEqual(record["mask"]["first_row"], 80)
        self.assertEqual(record["mask"]["x_spans"], [[40, 71]] * 20)
        h = HazardAssessor(self.config).assess(boxes[2], corridor=corridor)
        self.assertEqual(h["S_corridor"], 0)
        self.assertAlmostEqual(h["S_foot"], .5)
        future = HazardAssessor(self.config).assess(boxes[3], (-.3, 0), corridor=corridor)
        self.assertFalse(future["in_front"])
        self.assertGreater(future["C_future"], .9)

    def test_sloped_boundaries_and_no_front_object(self):
        labels = np.zeros((100, 200), np.uint8)
        for y in range(50, 100):
            labels[y, 100-y:101+y] = 1
        corridor = fit_corridor(labels, {7: [.4, .2, .6, .45]}, self.config)
        self.assertEqual(corridor.far, .5)
        self.assertIsNone(corridor.record()["limiting_track_id"])
        np.testing.assert_allclose(corridor.polygon(.5), [[0, 1], [1, 1], [.75, .5], [.25, .5]], atol=1e-7)
        # Regressing beyond the image at the near edge must invalidate the fit.
        labels[80:, :] = 1
        self.assertEqual(fit_corridor(labels, {}, self.config).reason, "invalid_fitted_boundaries")

    def test_invalid_and_degenerate_frames_in_live_pipeline(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        det = Detection((45, 50, 60, 100), "person", .99)
        pipeline = DangerPipeline(self.config)
        def step(t, labels):
            return pipeline.process_frame(frame, t, [det], semantic_labels=labels)
        result = step(0, self.labels)
        self.assertEqual(result["corridor"]["y_far"], 1)
        self.assertEqual(result["corridor"]["limiting_track_id"], 1)
        self.assertEqual(result["H_t"][0]["S_corridor"], 0)
        self.assertEqual(result["E_t"][0]["new_high_event"], 1)
        road = np.zeros_like(self.labels)
        result = step(.1, road)
        self.assertEqual(result["corridor"]["reason"], "no_seed_component")
        self.assertIsNone(result["H_t"][0]["danger_score"])
        self.assertEqual(result["global_risk"]["risk_label"], "Unknown")
        self.assertEqual(step(.2, self.labels)["E_t"][0]["new_high_event"], 0)
        self.assertTrue(fit_corridor(road, {}, DangerConfig(walkable_classes=[0])).valid)
        road[-1, 40:60] = 1
        self.assertEqual(fit_corridor(road, {}, self.config).reason, "insufficient_boundary_rows")


if __name__ == "__main__":
    unittest.main()
