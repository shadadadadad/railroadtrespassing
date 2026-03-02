#!/usr/bin/env python3
"""Analyze railroad crossing light states from video.

Workflow:
1. Calibrate ROIs (left/right signal lamps) from a representative frame.
2. Classify each frame into: off, ambig, left_on, right_on.
3. Export per-frame states and merged state intervals.
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

STATE_OFF = "off"
STATE_AMBIG = "ambig"
STATE_LEFT_ON = "left_on"
STATE_RIGHT_ON = "right_on"


@dataclass
class ROI:
    x: int
    y: int
    w: int
    h: int

    def crop(self, frame: np.ndarray) -> np.ndarray:
        return frame[self.y : self.y + self.h, self.x : self.x + self.w]


@dataclass
class FrameResult:
    frame_idx: int
    timestamp_s: float
    state: str
    left_score: float
    right_score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Railroad crossing light analyzer")
    parser.add_argument("video", type=Path, help="Input video path")
    parser.add_argument(
        "--roi-json",
        type=Path,
        default=None,
        help="Optional JSON with left/right ROI boxes. If omitted, interactive selection is used.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs"), help="Directory for CSV/JSON outputs"
    )
    parser.add_argument(
        "--sample-frame",
        type=int,
        default=0,
        help="Frame index used when interactively selecting ROIs",
    )
    parser.add_argument(
        "--on-threshold",
        type=float,
        default=0.18,
        help="Light activation threshold after normalization",
    )
    parser.add_argument(
        "--ambig-margin",
        type=float,
        default=0.05,
        help="Margin where left/right are too close => ambig",
    )
    return parser.parse_args()


def load_or_select_rois(video_path: Path, roi_json: Optional[Path], sample_frame: int) -> Dict[str, ROI]:
    if roi_json and roi_json.exists():
        data = json.loads(roi_json.read_text())
        return {k: ROI(**v) for k, v in data.items()}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, sample_frame)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Could not read sample frame for ROI selection.")

    print("Select LEFT signal ROI and press Enter/Space.")
    left = cv2.selectROI("Select ROIs", frame, showCrosshair=True, fromCenter=False)
    print("Select RIGHT signal ROI and press Enter/Space.")
    right = cv2.selectROI("Select ROIs", frame, showCrosshair=True, fromCenter=False)
    cv2.destroyAllWindows()

    rois = {
        "left": ROI(*map(int, left)),
        "right": ROI(*map(int, right)),
    }
    if roi_json:
        roi_json.write_text(json.dumps({k: asdict(v) for k, v in rois.items()}, indent=2))
        print(f"Saved ROI definitions to: {roi_json}")
    return rois


def lamp_score(crop: np.ndarray) -> float:
    """Robustly estimate lamp 'on-ness' against glare/day-night changes.

    Uses HSV-based red response + saturation weighting + adaptive brightness normalization.
    """
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Red hue wraps around 0 in HSV.
    red_mask = ((h <= 12) | (h >= 170)).astype(np.uint8)

    # High saturation rejects white glare/headlights.
    sat_weight = np.clip((s.astype(np.float32) - 40.0) / 215.0, 0.0, 1.0)

    # Adaptive brightness normalization using local percentile (helps night/day/weather shifts).
    v_float = v.astype(np.float32)
    v_norm = v_float / (np.percentile(v_float, 95) + 1e-6)
    v_norm = np.clip(v_norm, 0.0, 1.5)

    response = red_mask * sat_weight * v_norm
    return float(response.mean())


def classify_frame(
    frame: np.ndarray,
    left_roi: ROI,
    right_roi: ROI,
    on_threshold: float,
    ambig_margin: float,
) -> Tuple[str, float, float]:
    left_score = lamp_score(left_roi.crop(frame))
    right_score = lamp_score(right_roi.crop(frame))

    left_on = left_score >= on_threshold
    right_on = right_score >= on_threshold

    if left_on and right_on:
        state = STATE_AMBIG
    elif left_on and not right_on:
        state = STATE_LEFT_ON
    elif right_on and not left_on:
        state = STATE_RIGHT_ON
    else:
        if abs(left_score - right_score) < ambig_margin and max(left_score, right_score) > on_threshold * 0.7:
            state = STATE_AMBIG
        else:
            state = STATE_OFF

    return state, left_score, right_score


def merge_intervals(frame_results: List[FrameResult]) -> List[Dict[str, float | str]]:
    if not frame_results:
        return []

    intervals: List[Dict[str, float | str]] = []
    cur_state = frame_results[0].state
    start_t = frame_results[0].timestamp_s

    for prev, nxt in zip(frame_results, frame_results[1:]):
        if nxt.state != cur_state:
            intervals.append(
                {
                    "state": cur_state,
                    "start_s": start_t,
                    "end_s": prev.timestamp_s,
                    "duration_s": max(0.0, prev.timestamp_s - start_t),
                    "light_on": cur_state in (STATE_LEFT_ON, STATE_RIGHT_ON, STATE_AMBIG),
                }
            )
            cur_state = nxt.state
            start_t = nxt.timestamp_s

    last = frame_results[-1]
    intervals.append(
        {
            "state": cur_state,
            "start_s": start_t,
            "end_s": last.timestamp_s,
            "duration_s": max(0.0, last.timestamp_s - start_t),
            "light_on": cur_state in (STATE_LEFT_ON, STATE_RIGHT_ON, STATE_AMBIG),
        }
    )
    return intervals


def analyze_video(video_path: Path, rois: Dict[str, ROI], on_threshold: float, ambig_margin: float) -> List[FrameResult]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_results: List[FrameResult] = []
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        state, left_score, right_score = classify_frame(
            frame,
            rois["left"],
            rois["right"],
            on_threshold=on_threshold,
            ambig_margin=ambig_margin,
        )
        frame_results.append(
            FrameResult(
                frame_idx=idx,
                timestamp_s=idx / fps,
                state=state,
                left_score=left_score,
                right_score=right_score,
            )
        )
        idx += 1

    cap.release()
    return frame_results


def write_outputs(output_dir: Path, rois: Dict[str, ROI], frame_results: List[FrameResult]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    roi_path = output_dir / "rois.json"
    roi_path.write_text(json.dumps({k: asdict(v) for k, v in rois.items()}, indent=2))

    frame_csv = output_dir / "frame_states.csv"
    with frame_csv.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["frame_idx", "timestamp_s", "state", "left_score", "right_score"],
        )
        writer.writeheader()
        for r in frame_results:
            writer.writerow(asdict(r))

    intervals = merge_intervals(frame_results)
    intervals_path = output_dir / "intervals.json"
    intervals_path.write_text(json.dumps(intervals, indent=2))

    print(f"Saved: {roi_path}")
    print(f"Saved: {frame_csv}")
    print(f"Saved: {intervals_path}")


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        raise SystemExit(f"Video not found: {args.video}")

    rois = load_or_select_rois(args.video, args.roi_json, args.sample_frame)
    frame_results = analyze_video(args.video, rois, args.on_threshold, args.ambig_margin)
    write_outputs(args.output_dir, rois, frame_results)


if __name__ == "__main__":
    main()
