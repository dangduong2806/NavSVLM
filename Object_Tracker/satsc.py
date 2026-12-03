"""PIDNet semantic labels and SATSC geometry in normalized image coordinates."""
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np


PIDNET = Path(__file__).resolve().parents[1] / "PIDNet"
DEFAULT_WEIGHTS = PIDNET / "pretrained_models/cityscapes/PIDNet_S_Cityscapes_val.pt"


class PIDNetSegmenter:
    """Inference preprocessing and interpolation follow PIDNet/tools/custom.py."""

    def __init__(self, weights=DEFAULT_WEIGHTS, device=None):
        import torch

        # The upstream package imports itself as top-level 'models'.
        sys.path.insert(0, str(PIDNET))
        try:
            from models import pidnet
        finally:
            sys.path.pop(0)
        if Path(pidnet.__file__).resolve() != PIDNET / "models/pidnet.py":
            raise ImportError("Expected the models package from the local PIDNet checkout")
        self.weights = Path(weights).resolve()
        state = torch.load(self.weights, weights_only=True, map_location="cpu")
        state = state.get("state_dict", state)
        state = {k.removeprefix("module.").removeprefix("model."): v for k, v in state.items()}
        model = pidnet.get_pred_model("pidnet-s", 19)
        # Training checkpoints contain auxiliary heads. Require all inference tensors.
        model.load_state_dict({k: state[k] for k in model.state_dict() if k in state}, strict=True)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).isdigit():
            device = f"cuda:{device}"
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()

    def __call__(self, frame):
        import torch
        import torch.nn.functional as F

        h, w = frame.shape[:2]
        # PIDNet fuses branches at H//8 x W//8. Pad, then crop to preserve coordinates.
        padded = cv2.copyMakeBorder(frame, 0, (-h) % 8, 0, (-w) % 8, cv2.BORDER_REPLICATE)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.
        rgb -= (0.485, 0.456, 0.406)
        rgb /= (0.229, 0.224, 0.225)
        with torch.inference_mode():
            batch = torch.from_numpy(rgb.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
            logits = F.interpolate(self.model(batch), padded.shape[:2], mode="bilinear", align_corners=True)
            return logits[0, :, :h, :w].argmax(0).to(torch.uint8).cpu().numpy()


@dataclass
class Corridor:
    shape: tuple
    y0: float
    edges: object = None  # [[left slope, right slope], [left intercept, right intercept]]
    far: float = None
    limiting_ids: tuple = ()
    reason: str = None

    @property
    def valid(self):
        return self.edges is not None

    def bounds(self, y):
        return y * self.edges[0] + self.edges[1]

    def polygon(self, far):
        left, right = self.bounds(1)
        top_left, top_right = self.bounds(far)
        return np.float32([(left, 1), (right, 1), (top_right, far), (top_left, far)])

    def contact(self, box):
        """Step 09 includes point contact. Step 15 measures positive length."""
        x1, _, x2, y = box
        if not self.y0 <= y <= 1:
            return False, 0.
        left, right = self.bounds(y)
        length = min(x2, right) - max(x1, left)
        return bool(length >= -1e-12), float(np.clip(length / (x2 - x1), 0, 1))

    def record(self):
        """Lossless binary mask: each row stores its [start, stop) foreground span.

        Rows before first_row and after the spans are zero. Pixel (u,v) is
        sampled at (u/W,v/H), so y_far=1 has no foreground pixel centers.
        """
        h, w = self.shape
        mask = {"shape": [h, w], "first_row": h, "x_spans": []}
        vertices = None
        if self.valid:
            vertices = self.polygon(self.far).tolist()
            rows = np.flatnonzero(np.arange(h) / h >= self.far)
            if rows.size:
                bounds = rows[:, None] / h * self.edges[0] + self.edges[1]
                spans = np.ceil(bounds * w - 1e-10).astype(int)
                spans[:, 1] = np.floor(bounds[:, 1] * w + 1e-10).astype(int) + 1
                mask.update(first_row=int(rows[0]), x_spans=spans.clip(0, w).tolist())
        return {"valid": self.valid, "reason": self.reason, "vertices": vertices,
                "y_far": self.far, "limiting_track_id": next(iter(self.limiting_ids), None),
                "limiting_track_ids": list(self.limiting_ids), "mask": mask}


def seed_bounds(shape, config):
    """Half-open pixel bounds of the bottom-center seed used for fitting and display."""
    h, w = shape
    seed_width = max(1, round(config.seed_width * w))
    left = (w - seed_width) // 2
    return left, h - max(1, round(config.seed_height * h)), left + seed_width, h


def fit_corridor(labels, boxes, config):
    """Fit the ego-connected component, then truncate at the closest front box."""
    h, w = labels.shape
    corridor = Corridor((h, w), config.v_h)
    walkable = np.isin(labels, config.walkable_classes).astype(np.uint8)
    _, components = cv2.connectedComponents(walkable, connectivity=8)
    # Prefer the component covering the most seed pixels. Ties follow label order.
    x0, y0, x1, y1 = seed_bounds(labels.shape, config)
    seed = components[y0:y1, x0:x1]
    ids = seed[seed != 0]
    if not ids.size:
        corridor.reason = "no_seed_component"
        return corridor
    component = components == np.bincount(ids).argmax()
    left = component.argmax(axis=1)
    right = w - 1 - component[:, ::-1].argmax(axis=1)
    rows = np.flatnonzero(component.any(axis=1) & (right > left) & (np.arange(h) / h >= config.v_h))
    if rows.size < 2:
        corridor.reason = "insufficient_boundary_rows"
        return corridor
    design = np.column_stack([rows / h, np.ones(rows.size)])
    edges = np.linalg.lstsq(design, np.column_stack([left[rows], right[rows]]) / w, rcond=None)[0]
    endpoints = np.array([[config.v_h, 1.], [1., 1.]]) @ edges
    if (endpoints.min() < -1e-12 or endpoints.max() > 1 + 1e-12
            or np.any(endpoints[:, 0] >= endpoints[:, 1] - 1e-12)):
        corridor.reason = "invalid_fitted_boundaries"
        return corridor
    corridor.edges = edges
    front = [(i, box[3]) for i, box in boxes.items() if corridor.contact(box)[0]]
    corridor.far = float(max((y for _, y in front), default=config.v_h))
    corridor.limiting_ids = tuple(i for i, y in front if y == corridor.far)
    return corridor
