"""
Real-time posture feedback prototype.

Run front mode:
    python3 pose_realtime.py --mode front

Run side mode:
    python3 pose_realtime.py --mode side

Controls:
    q: quit
    c: recalibrate
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from pose_analyzer import (
    Point,
    assess_relative_risks,
    build_baseline,
    compute_posture_metrics,
)


os.environ.setdefault("MPLCONFIGDIR", str(Path("/private/tmp/ergo_mpl_cache")))

RISK_HOLD_SECONDS = 5.0
CALIBRATION_SECONDS = 3.0

RISK_LABELS = {
    "shoulder_asymmetry": "어깨 비대칭",
    "head_offset": "머리 중심 이탈",
    "head_forward": "머리 전방 이동",
    "trunk_lean": "몸통 기울어짐",
    "neck_flexion": "목 숙임",
}

RISK_FEEDBACK = {
    "shoulder_asymmetry": "양쪽 어깨 높이를 맞춰보세요.",
    "head_offset": "머리를 몸통 중심으로 되돌려보세요.",
    "head_forward": "귀가 어깨 위에 오도록 목을 세워보세요.",
    "trunk_lean": "상체가 한쪽으로 치우치지 않게 맞춰보세요.",
    "neck_flexion": "시선을 조금 올리고 목 숙임을 줄여보세요.",
}

MODE_TITLES = {
    "front": "정면 모드: 좌우 비대칭 분석",
    "side": "측면 모드: 목 숙임 분석",
}

MODE_GUIDE = {
    "front": "카메라를 정면에 두고 양쪽 어깨가 보이도록 맞춰주세요.",
    "side": "카메라를 옆에 두고 귀-어깨 라인이 보이도록 맞춰주세요.",
}

MEDIAPIPE_NAMES = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

VISIBLE_UPPER_BODY_POINTS = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)

UPPER_BODY_CONNECTIONS = (
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("front", "side"),
        default="front",
        help="front: 정면 좌우 비대칭, side: 측면 목 숙임",
    )
    return parser.parse_args()


def landmarks_from_mediapipe(results) -> dict[str, Point]:
    pose_landmarks = results.pose_landmarks
    if pose_landmarks is None:
        return {}

    points = {}
    for name, index in MEDIAPIPE_NAMES.items():
        landmark = pose_landmarks.landmark[index]
        points[name] = Point(
            x=float(landmark.x),
            y=float(landmark.y),
            visibility=float(getattr(landmark, "visibility", 1.0)),
        )
    return points


def feedback_lines_for_risks(risk_names: list[str]) -> list[str]:
    return [f"{RISK_LABELS[name]}: {RISK_FEEDBACK[name]}" for name in risk_names]


@lru_cache(maxsize=8)
def load_font(size: int):
    from PIL import ImageFont

    font_paths = [
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
        "/Library/Fonts/Arial Unicode.ttf",
    ]
    for font_path in font_paths:
        if Path(font_path).exists():
            return ImageFont.truetype(font_path, size=size)
    return ImageFont.load_default()


def draw_round_rect(draw, box, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def draw_status_pill(draw, x: int, y: int, text: str, fill, font) -> None:
    text_box = draw.textbbox((0, 0), text, font=font)
    text_width = text_box[2] - text_box[0]
    draw_round_rect(draw, (x, y, x + text_width + 34, y + 34), 17, fill)
    draw.text((x + 17, y + 7), text, font=font, fill=(255, 255, 255, 255))


def draw_metric_card(draw, x: int, y: int, label: str, value: str, font_label, font_value) -> None:
    draw_round_rect(draw, (x, y, x + 170, y + 78), 12, (255, 255, 255, 225))
    draw.text((x + 16, y + 13), label, font=font_label, fill=(80, 90, 105, 255))
    draw.text((x + 16, y + 38), value, font=font_value, fill=(28, 38, 52, 255))


def draw_upper_body_skeleton(cv2, frame, landmarks: dict[str, Point], mode: str, min_visibility: float = 0.45) -> None:
    height, width = frame.shape[:2]

    def to_pixel(point: Point) -> tuple[int, int]:
        return int(point.x * width), int(point.y * height)

    for start_name, end_name in UPPER_BODY_CONNECTIONS:
        start = landmarks.get(start_name)
        end = landmarks.get(end_name)
        if not start or not end or start.visibility < min_visibility or end.visibility < min_visibility:
            continue
        cv2.line(frame, to_pixel(start), to_pixel(end), (84, 197, 180), 3, cv2.LINE_AA)

    for name in VISIBLE_UPPER_BODY_POINTS:
        point = landmarks.get(name)
        if not point or point.visibility < min_visibility:
            continue
        x, y = to_pixel(point)
        radius = 7 if "shoulder" in name else 6
        cv2.circle(frame, (x, y), radius + 2, (20, 27, 36), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), radius, (235, 245, 255), -1, cv2.LINE_AA)

    # Side mode keeps face dots hidden but shows the ear-to-shoulder reference line.
    if mode == "side":
        ears = [landmarks.get("left_ear"), landmarks.get("right_ear")]
        ears = [point for point in ears if point and point.visibility >= min_visibility]
        shoulders = [landmarks.get("left_shoulder"), landmarks.get("right_shoulder")]
        shoulders = [point for point in shoulders if point and point.visibility >= min_visibility]
        if ears and shoulders:
            ear = ears[0]
            shoulder = shoulders[0] if len(shoulders) == 1 else Point(
                sum(p.x for p in shoulders) / len(shoulders),
                sum(p.y for p in shoulders) / len(shoulders),
                min(p.visibility for p in shoulders),
            )
            cv2.line(frame, to_pixel(ear), to_pixel(shoulder), (80, 140, 255), 3, cv2.LINE_AA)
            cv2.circle(frame, to_pixel(ear), 6, (80, 140, 255), -1, cv2.LINE_AA)


def draw_posture_ui(cv2, frame, state: dict) -> None:
    from PIL import Image, ImageDraw
    import numpy as np

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    canvas = Image.fromarray(frame_rgb).convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    width, height = canvas.size
    title_font = load_font(25)
    body_font = load_font(18)
    small_font = load_font(15)
    metric_font = load_font(23)

    status = state["status"]
    status_colors = {
        "stable": (34, 151, 95, 255),
        "calibrating": (68, 124, 220, 255),
        "pending": (225, 145, 35, 255),
        "risk": (205, 62, 62, 255),
        "missing": (118, 126, 140, 255),
    }
    status_text = {
        "stable": "안정",
        "calibrating": "기준 저장",
        "pending": "관찰 중",
        "risk": "교정 필요",
        "missing": "인식 대기",
    }[status]

    draw_round_rect(draw, (18, 18, min(width - 18, 820), 174), 18, (246, 248, 250, 224))
    draw.text((40, 35), state["mode_title"], font=title_font, fill=(28, 38, 52, 255))
    draw_status_pill(draw, 40, 78, status_text, status_colors[status], body_font)
    draw.text(
        (40, 122),
        "처음 3초 정자세 기준 저장 후, 5초 이상 지속되는 위험 자세만 경고합니다.",
        font=small_font,
        fill=(80, 90, 105, 255),
    )

    draw_metric_card(draw, 258, 78, "현재 유지 시간", f"{state['max_pending_sec']:.1f}s", small_font, metric_font)
    draw_metric_card(draw, 442, 78, "누적 위험", f"{state['total_risk_count']}회", small_font, metric_font)

    panel_top = max(192, height - 184)
    draw_round_rect(draw, (18, panel_top, min(width - 18, 820), height - 18), 18, (20, 27, 36, 214))

    if status == "risk":
        headline = "지금 자세를 교정해 주세요"
        lines = feedback_lines_for_risks(state["sustained_risks"])
        accent = status_colors["risk"]
    elif status == "calibrating":
        headline = "정자세 기준을 저장하고 있습니다"
        remaining = max(0.0, CALIBRATION_SECONDS - state["max_pending_sec"])
        lines = [state["mode_guide"], f"남은 시간 {remaining:.1f}초"]
        accent = status_colors["calibrating"]
    elif status == "pending":
        headline = "위험 자세 후보를 확인 중입니다"
        lines = [
            f"{RISK_LABELS[name]} {elapsed:.1f}/{RISK_HOLD_SECONDS:.0f}초"
            for name, elapsed in state["pending_risks"][:3]
        ]
        accent = status_colors["pending"]
    elif status == "missing":
        headline = "상체 관절을 인식하는 중입니다"
        lines = [state.get("message") or state["mode_guide"]]
        accent = status_colors["missing"]
    else:
        headline = "현재 자세가 안정적입니다"
        lines = ["이 자세를 유지하면서 실습을 진행하세요."]
        accent = status_colors["stable"]

    draw_round_rect(draw, (38, panel_top + 26, 46, panel_top + 126), 4, accent)
    draw.text((62, panel_top + 24), headline, font=title_font, fill=(255, 255, 255, 255))
    for idx, line in enumerate(lines[:3]):
        draw.text((64, panel_top + 68 + idx * 28), line, font=body_font, fill=(226, 232, 240, 255))

    if state.get("metrics"):
        metrics = state["metrics"]
        trunk_text = "-" if metrics["trunk_lean_deg"] is None else f"{metrics['trunk_lean_deg']}°"
        head_text = "-" if metrics["head_offset_pct"] is None else f"{metrics['head_offset_pct']}%"
        neck_text = "-" if metrics["neck_flexion_deg"] is None else f"{metrics['neck_flexion_deg']}°"
        metric_text = f"어깨 {metrics['shoulder_tilt_deg']}° · 몸통 {trunk_text} · 머리 {head_text} · 목 {neck_text}"
        draw.text((40, height - 38), metric_text, font=small_font, fill=(178, 190, 205, 255))

    composed = Image.alpha_composite(canvas, overlay).convert("RGB")
    frame[:, :] = cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def open_camera(cv2, device_indexes: tuple[int, ...] = (0, 1, 2, 3)):
    for device_index in device_indexes:
        cap = cv2.VideoCapture(device_index)
        if cap.isOpened():
            print(f"Opened camera device index: {device_index}")
            return cap
        cap.release()
    return None


def print_camera_help() -> None:
    print()
    print("Could not open webcam.")
    print("Most likely cause on macOS: Terminal/VS Code does not have Camera permission.")
    print("Enable Camera permission for Terminal or Visual Studio Code, then reopen it.")


def base_state(mode: str, risk_counts: dict[str, int], metrics=None) -> dict:
    return {
        "mode_title": MODE_TITLES[mode],
        "mode_guide": MODE_GUIDE[mode],
        "sustained_risks": [],
        "pending_risks": [],
        "max_pending_sec": 0.0,
        "total_risk_count": sum(risk_counts.values()),
        "metrics": metrics,
    }


def main() -> None:
    args = parse_args()
    mode = args.mode

    try:
        import cv2
        import mediapipe as mp
    except ModuleNotFoundError as error:
        print(f"Missing optional package: {error.name}")
        print("Install with: python3 -m pip install -r requirements-pose.txt")
        return

    mp_pose = mp.solutions.pose
    cap = open_camera(cv2)
    if cap is None:
        print_camera_help()
        return

    print(f"Mode: {mode} | {MODE_TITLES[mode]}")
    print(f"Calibration: hold your normal posture for {CALIBRATION_SECONDS:.1f} seconds")
    print(f"Risk warning threshold: {RISK_HOLD_SECONDS:.1f} seconds")
    print("Controls: q = quit, c = recalibrate")

    active_risk_names = ["shoulder_asymmetry", "head_offset", "trunk_lean"] if mode == "front" else ["neck_flexion", "head_forward", "trunk_lean"]
    risk_counts = {name: 0 for name in active_risk_names}
    risk_start_times: dict[str, float | None] = {name: None for name in active_risk_names}
    risk_alert_active: dict[str, bool] = {name: False for name in active_risk_names}
    last_alert_names: set[str] = set()

    baseline_metrics: dict[str, float | None] | None = None
    calibration_start: float | None = None
    calibration_samples: list[dict] = []

    with mp_pose.Pose(
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as pose:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb)

            if results.pose_landmarks:
                try:
                    landmarks = landmarks_from_mediapipe(results)
                    draw_upper_body_skeleton(cv2, frame, landmarks, mode)
                    metrics = asdict(compute_posture_metrics(landmarks))
                    now = time.monotonic()

                    if baseline_metrics is None:
                        if calibration_start is None:
                            calibration_start = now
                        calibration_samples.append(metrics)
                        elapsed_calibration = now - calibration_start

                        if elapsed_calibration >= CALIBRATION_SECONDS and calibration_samples:
                            baseline_metrics = build_baseline(calibration_samples)
                            print("Calibration complete:", baseline_metrics)
                        else:
                            state = base_state(mode, risk_counts, metrics)
                            state.update(
                                {
                                    "status": "calibrating",
                                    "max_pending_sec": elapsed_calibration,
                                }
                            )
                            draw_posture_ui(cv2, frame, state)
                            cv2.imshow("Ergo Pose Analyzer", frame)
                            key = cv2.waitKey(1) & 0xFF
                            if key == ord("q"):
                                break
                            if key == ord("c"):
                                calibration_start = None
                                calibration_samples = []
                                baseline_metrics = None
                            continue

                    relative_risks = assess_relative_risks(metrics, baseline_metrics, mode)
                    sustained_risks = []
                    pending_risks = []

                    for name, is_risk in relative_risks.items():
                        if is_risk:
                            if risk_start_times[name] is None:
                                risk_start_times[name] = now
                            elapsed = now - risk_start_times[name]
                            if elapsed >= RISK_HOLD_SECONDS:
                                sustained_risks.append(name)
                                if not risk_alert_active[name]:
                                    risk_counts[name] += 1
                                    risk_alert_active[name] = True
                            else:
                                pending_risks.append((name, elapsed))
                        else:
                            risk_start_times[name] = None
                            risk_alert_active[name] = False

                    if sustained_risks:
                        new_alerts = set(sustained_risks) - last_alert_names
                        if new_alerts:
                            print("\aPosture feedback:", "; ".join(feedback_lines_for_risks(sorted(new_alerts))))
                        last_alert_names = set(sustained_risks)
                    else:
                        last_alert_names = set()

                    state = base_state(mode, risk_counts, metrics)
                    state.update(
                        {
                            "status": "risk" if sustained_risks else "pending" if pending_risks else "stable",
                            "sustained_risks": sustained_risks,
                            "pending_risks": pending_risks,
                            "max_pending_sec": max([elapsed for _, elapsed in pending_risks], default=0.0),
                        }
                    )
                    draw_posture_ui(cv2, frame, state)
                except ValueError as error:
                    state = base_state(mode, risk_counts)
                    state.update({"status": "missing", "message": str(error)})
                    draw_posture_ui(cv2, frame, state)
            else:
                state = base_state(mode, risk_counts)
                state.update({"status": "missing"})
                draw_posture_ui(cv2, frame, state)

            cv2.imshow("Ergo Pose Analyzer", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                baseline_metrics = None
                calibration_start = None
                calibration_samples = []
                risk_start_times = {name: None for name in active_risk_names}
                risk_alert_active = {name: False for name in active_risk_names}
                last_alert_names = set()
                print("Recalibration started. Hold your normal posture.")

    cap.release()
    cv2.destroyAllWindows()
    print("Risk counts:", risk_counts)


if __name__ == "__main__":
    main()
