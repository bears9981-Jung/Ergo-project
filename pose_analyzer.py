"""
Pose analysis rules for Ergo Project.

The camera module sends MediaPipe-like landmark coordinates to this module.
This file keeps the posture math separate from webcam/UI code so the rules can
be tested without a camera.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    visibility: float = 1.0


@dataclass(frozen=True)
class PostureMetrics:
    shoulder_tilt_deg: float
    shoulder_height_diff_pct: float
    trunk_lean_deg: float | None
    head_offset_pct: float | None
    neck_flexion_deg: float | None


@dataclass(frozen=True)
class PostureThresholds:
    min_visibility: float = 0.45


REQUIRED_UPPER_BODY_LANDMARKS = (
    "left_shoulder",
    "right_shoulder",
)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def midpoint(a: Point, b: Point) -> Point:
    return Point((a.x + b.x) / 2, (a.y + b.y) / 2, min(a.visibility, b.visibility))


def angle_between_vectors_deg(v1: tuple[float, float], v2: tuple[float, float]) -> float:
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    mag1 = math.hypot(v1[0], v1[1])
    mag2 = math.hypot(v2[0], v2[1])
    if mag1 == 0 or mag2 == 0:
        return 0.0
    cos_value = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_value))


def require_landmarks(
    landmarks: Mapping[str, Point],
    names: tuple[str, ...],
    min_visibility: float,
) -> None:
    missing = [name for name in names if name not in landmarks]
    if missing:
        raise ValueError(f"필수 상체 좌표가 없습니다: {', '.join(missing)}")

    low_visibility = [
        name for name in names if landmarks[name].visibility < min_visibility
    ]
    if low_visibility:
        raise ValueError(f"상체 관절 인식 신뢰도가 낮습니다: {', '.join(low_visibility)}")


def visible_point(
    landmarks: Mapping[str, Point],
    name: str,
    min_visibility: float,
) -> Point | None:
    point = landmarks.get(name)
    if point is None or point.visibility < min_visibility:
        return None
    return point


def compute_posture_metrics(
    landmarks: Mapping[str, Point],
    thresholds: PostureThresholds = PostureThresholds(),
) -> PostureMetrics:
    require_landmarks(landmarks, REQUIRED_UPPER_BODY_LANDMARKS, thresholds.min_visibility)

    left_shoulder = landmarks["left_shoulder"]
    right_shoulder = landmarks["right_shoulder"]
    shoulder_width = max(distance(left_shoulder, right_shoulder), 0.001)
    shoulder_mid = midpoint(left_shoulder, right_shoulder)

    shoulder_tilt_deg = abs(
        math.degrees(
            math.atan2(
                right_shoulder.y - left_shoulder.y,
                right_shoulder.x - left_shoulder.x,
            )
        )
    )
    shoulder_height_diff_pct = abs(left_shoulder.y - right_shoulder.y) / shoulder_width * 100

    trunk_lean_deg = None
    left_hip = visible_point(landmarks, "left_hip", thresholds.min_visibility)
    right_hip = visible_point(landmarks, "right_hip", thresholds.min_visibility)
    if left_hip and right_hip:
        hip_mid = midpoint(left_hip, right_hip)
        hip_to_shoulder = (shoulder_mid.x - hip_mid.x, shoulder_mid.y - hip_mid.y)
        trunk_lean_deg = angle_between_vectors_deg(hip_to_shoulder, (0, -1))

    head_offset_pct = None
    nose = visible_point(landmarks, "nose", thresholds.min_visibility)
    if nose:
        head_offset_pct = abs(nose.x - shoulder_mid.x) / shoulder_width * 100

    neck_flexion_deg = None
    visible_ears = [
        point
        for point in (
            visible_point(landmarks, "left_ear", thresholds.min_visibility),
            visible_point(landmarks, "right_ear", thresholds.min_visibility),
        )
        if point is not None
    ]
    if visible_ears:
        ear_mid = visible_ears[0] if len(visible_ears) == 1 else midpoint(visible_ears[0], visible_ears[1])
        shoulder_to_ear = (ear_mid.x - shoulder_mid.x, ear_mid.y - shoulder_mid.y)
        neck_flexion_deg = angle_between_vectors_deg(shoulder_to_ear, (0, -1))

    return PostureMetrics(
        shoulder_tilt_deg=round(shoulder_tilt_deg, 1),
        shoulder_height_diff_pct=round(shoulder_height_diff_pct, 1),
        trunk_lean_deg=round(trunk_lean_deg, 1) if trunk_lean_deg is not None else None,
        head_offset_pct=round(head_offset_pct, 1) if head_offset_pct is not None else None,
        neck_flexion_deg=round(neck_flexion_deg, 1) if neck_flexion_deg is not None else None,
    )


def metric_average(values: list[float | None]) -> float | None:
    present_values = [value for value in values if value is not None]
    if not present_values:
        return None
    return sum(present_values) / len(present_values)


def build_baseline(metric_samples: list[dict]) -> dict[str, float | None]:
    return {
        "shoulder_tilt_deg": metric_average([sample["shoulder_tilt_deg"] for sample in metric_samples]),
        "trunk_lean_deg": metric_average([sample["trunk_lean_deg"] for sample in metric_samples]),
        "head_offset_pct": metric_average([sample["head_offset_pct"] for sample in metric_samples]),
        "neck_flexion_deg": metric_average([sample["neck_flexion_deg"] for sample in metric_samples]),
    }


def assess_relative_risks(
    metrics: dict,
    baseline: dict[str, float | None],
    mode: str,
) -> dict[str, bool]:
    front_thresholds = {
        "shoulder_asymmetry": ("shoulder_tilt_deg", 7.0),
        "head_offset": ("head_offset_pct", 18.0),
        "trunk_lean": ("trunk_lean_deg", 10.0),
    }
    side_thresholds = {
        "neck_flexion": ("neck_flexion_deg", 12.0),
        "head_forward": ("head_offset_pct", 16.0),
        "trunk_lean": ("trunk_lean_deg", 10.0),
    }
    selected = front_thresholds if mode == "front" else side_thresholds
    risks = {name: False for name in selected}

    for risk_name, (metric_name, threshold) in selected.items():
        current = metrics.get(metric_name)
        base = baseline.get(metric_name)
        if current is None or base is None:
            continue
        risks[risk_name] = abs(current - base) > threshold

    return risks


def demo_landmarks() -> dict[str, Point]:
    return {
        "nose": Point(0.51, 0.25),
        "left_ear": Point(0.46, 0.25),
        "right_ear": Point(0.56, 0.25),
        "left_shoulder": Point(0.40, 0.45),
        "right_shoulder": Point(0.60, 0.46),
        "left_hip": Point(0.43, 0.72),
        "right_hip": Point(0.57, 0.72),
    }


def run_tests() -> None:
    stable = demo_landmarks()
    stable_metrics = compute_posture_metrics(stable)
    assert stable_metrics.shoulder_tilt_deg < 8

    shoulders_only = {
        "left_shoulder": Point(0.40, 0.45),
        "right_shoulder": Point(0.60, 0.46),
    }
    shoulders_only_metrics = compute_posture_metrics(shoulders_only)
    assert shoulders_only_metrics.head_offset_pct is None
    assert shoulders_only_metrics.trunk_lean_deg is None

    baseline = build_baseline([stable_metrics.__dict__])
    tilted = dict(stable_metrics.__dict__)
    tilted["shoulder_tilt_deg"] = baseline["shoulder_tilt_deg"] + 9
    assert assess_relative_risks(tilted, baseline, "front")["shoulder_asymmetry"] is True

    side_neck = dict(stable_metrics.__dict__)
    side_neck["neck_flexion_deg"] = baseline["neck_flexion_deg"] + 15
    assert assess_relative_risks(side_neck, baseline, "side")["neck_flexion"] is True

    print("Pose analyzer tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true", help="Run posture rule tests.")
    args = parser.parse_args()

    if args.test:
        run_tests()
        return

    print(compute_posture_metrics(demo_landmarks()))


if __name__ == "__main__":
    main()
