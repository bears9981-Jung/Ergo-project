from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from statistics import mean
from typing import Iterable


DATA_PATH = Path(__file__).with_name("sessions.csv")
RISK_COLUMNS = ["neck_risk", "back_risk", "shoulder_risk", "handpiece_deviation"]
RISK_LABELS = {
    "neck_risk": "목 굴곡",
    "back_risk": "허리 굽힘",
    "shoulder_risk": "어깨 비대칭",
    "handpiece_deviation": "핸드피스 각도",
}


@dataclass
class Session:
    date: str
    tooth_number: int
    cavity_class: int
    duration_min: int
    posture_score: float
    avg_risk_duration_sec: float
    neck_risk: int
    back_risk: int
    shoulder_risk: int
    handpiece_deviation: int
    tooth_group: str
    arch: str
    side: str
    region: str
    feedback: str


FIELDNAMES = list(Session.__dataclass_fields__.keys())


def classify_tooth(tooth_number: int) -> dict[str, str]:
    if tooth_number < 11 or tooth_number > 48:
        raise ValueError("치아 번호는 FDI 기준 11-48 범위로 입력하세요.")

    quadrant = tooth_number // 10
    position = tooth_number % 10
    if quadrant not in {1, 2, 3, 4} or position not in range(1, 9):
        raise ValueError("올바른 FDI 치아 번호가 아닙니다. 예: 16, 24, 31, 46")

    return {
        "tooth_group": f"{quadrant}0번대",
        "arch": "상악" if quadrant in {1, 2} else "하악",
        "side": "우측" if quadrant in {1, 4} else "좌측",
        "region": "전치부" if position <= 3 else "구치부",
    }


def cavity_label(cavity_class: int) -> str:
    labels = {
        1: "Class I - 구치부 교합면 중심",
        2: "Class II - 구치부 인접면 포함",
        3: "Class III - 전치부 인접면",
        4: "Class IV - 전치부 절단각 포함",
        5: "Class V - 치경부",
    }
    return labels.get(cavity_class, "기타")


def calculate_posture_score(
        
    neck_risk: int,
    back_risk: int,
    shoulder_risk: int,
    handpiece_deviation: int,
    avg_risk_duration_sec: float,
) -> float:
    penalty = (
        neck_risk * 1.5
        + back_risk * 1.5
        + shoulder_risk * 1.0
        + handpiece_deviation * 1.0
        + avg_risk_duration_sec * 0.1
    )
    raw_score = 100 - penalty
    return max(0.0, min(100.0, round(raw_score, 1)))
  


def score_grade(posture_score: int|float) -> str:
    if posture_score >= 85:
        return "안정"
    if posture_score >= 70:
        return "주의"
    if posture_score >= 50:
        return "개선 필요"
    return "고위험"


def score_color(posture_score: int|float) -> str:
    if posture_score >= 85:
        return "#047857"
    if posture_score >= 70:
        return "#075985"
    if posture_score >= 50:
        return "#92400e"
    return "#b91c1c"


def build_feedback(
    posture_score: int,
    neck_risk: int,
    back_risk: int,
    shoulder_risk: int,
    handpiece_deviation: int,
) -> str:
    risks = {
        "목 굴곡": neck_risk,
        "허리 굽힘": back_risk,
        "어깨 비대칭": shoulder_risk,
        "핸드피스 각도": handpiece_deviation,
    }
    main_risk, main_count = max(risks.items(), key=lambda item: item[1])
    grade = score_grade(posture_score)

    if posture_score >= 85:
        tone = "자세 안정성이 좋은 세션입니다."
    elif posture_score >= 70:
        tone = "전반적으로 양호하지만 반복 위험 자세를 줄이면 좋습니다."
    elif posture_score >= 50:
        tone = "자세 안정성 개선이 필요한 세션입니다."
    else:
        tone = "고위험 자세 패턴이 반복된 세션입니다."

    return f"{tone} 점수 등급은 {grade}이며, 가장 많이 관찰된 항목은 {main_risk}({main_count}회)입니다."


def make_session(
    session_date: date,
    tooth_number: int,
    cavity_class: int,
    duration_min: int,
    avg_risk_duration_sec: float,
    neck_risk: int,
    back_risk: int,
    shoulder_risk: int,
    handpiece_deviation: int,
) -> Session:
    posture_score = calculate_posture_score(
        neck_risk,
        back_risk,
        shoulder_risk,
        handpiece_deviation,
        avg_risk_duration_sec,
    )
    return Session(
        date=session_date.isoformat(),
        tooth_number=tooth_number,
        cavity_class=cavity_class,
        duration_min=duration_min,
        posture_score=posture_score,
        avg_risk_duration_sec=avg_risk_duration_sec,
        neck_risk=neck_risk,
        back_risk=back_risk,
        shoulder_risk=shoulder_risk,
        handpiece_deviation=handpiece_deviation,
        feedback=build_feedback(
            posture_score,
            neck_risk,
            back_risk,
            shoulder_risk,
            handpiece_deviation,
        ),
        **classify_tooth(tooth_number),
    )


def load_sessions(path: Path = DATA_PATH) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def save_session(session: Session, path: Path = DATA_PATH) -> None:
    path_exists = path.exists()
    with path.open("a", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if not path_exists:
            writer.writeheader()
        writer.writerow(asdict(session))


def seed_sample_data(path: Path = DATA_PATH) -> None:
    if path.exists():
        return
    samples = [
        make_session(date(2026, 5, 1), 16, 1, 35, 12.0, 9, 7, 5, 10),
        make_session(date(2026, 5, 4), 26, 2, 42, 10.0, 8, 5, 6, 8),
        make_session(date(2026, 5, 8), 11, 3, 28, 8.0, 4, 3, 4, 5),
        make_session(date(2026, 5, 12), 36, 1, 46, 7.0, 5, 4, 3, 5),
        make_session(date(2026, 5, 16), 46, 2, 50, 6.0, 3, 3, 2, 4),
    ]
    for sample in samples:
        save_session(sample, path)


def numeric_values(rows: Iterable[dict[str, str]], key: str) -> list[int]:
    return [int(row[key]) for row in rows if str(row.get(key, "")).strip()]

def score_values(rows: list[dict[str, str]]) -> list[float]:
    return [
        float(row["posture_score"])
        for row in rows
        if str(row.get("posture_score", "")).strip()
    ]


def sorted_sessions(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return sorted(rows, key=lambda row: row["date"])


def risk_totals(rows: list[dict[str, str]]) -> dict[str, int]:
    return {
        RISK_LABELS[column]: sum(numeric_values(rows, column))
        for column in RISK_COLUMNS
    }


def group_average(rows: list[dict[str, str]], key: str) -> dict[str, float]:
    grouped: dict[str, list[float]] = {}
    for row in rows:
        grouped.setdefault(str(row[key]), []).append(float(row["posture_score"]))
    return {
        label: round(mean(values), 1)
        for label, values in sorted(grouped.items(), key=lambda item: item[0])
    }


def score_average(rows: list[dict[str, str]]) -> float:
    scores = score_values(rows)
    return round(mean(scores), 1) if scores else 0


def format_score(value: int | float) -> str:
    return f"{float(value):.1f}"


def format_signed_score(value: int | float) -> str:
    return f"{float(value):+.1f}"


def rows_within_days(rows: list[dict[str, str]], days: int) -> list[dict[str, str]]:
    if not rows:
        return []
    ordered = sorted_sessions(rows)
    latest_date = datetime.strptime(ordered[-1]["date"], "%Y-%m-%d").date()
    start_date = latest_date - timedelta(days=days - 1)
    return [
        row
        for row in rows
        if datetime.strptime(row["date"], "%Y-%m-%d").date() >= start_date
    ]


def average_score_label(rows: list[dict[str, str]]) -> str:
    if not rows:
        return "-"
    return f"{format_score(score_average(rows))}점"


def total_duration(rows: list[dict[str, str]]) -> int:
    return sum(numeric_values(rows, "duration_min"))


def risk_rate_per_hour(rows: list[dict[str, str]]) -> float:
    minutes = total_duration(rows)
    if minutes == 0:
        return 0
    total_risk = sum(sum(numeric_values(rows, key)) for key in RISK_COLUMNS)
    return round(total_risk / minutes * 60, 1)


def risk_per_session(rows: list[dict[str, str]]) -> float:
    if not rows:
        return 0
    total_risk = sum(sum(numeric_values(rows, key)) for key in RISK_COLUMNS)
    return round(total_risk / len(rows), 1)


def top_risk(rows: list[dict[str, str]]) -> tuple[str, int]:
    totals = risk_totals(rows)
    if not totals:
        return ("-", 0)
    return max(totals.items(), key=lambda item: item[1])


def weakest_group(rows: list[dict[str, str]], key: str) -> tuple[str, float]:
    averages = group_average(rows, key)
    if not averages:
        return ("-", 0)
    return min(averages.items(), key=lambda item: item[1])



def recent_delta(rows: list[dict[str, str]]) -> float:
    ordered = sorted_sessions(rows)
    if len(ordered) < 2:
        return 0.0
    return float(ordered[-1]["posture_score"]) - float(ordered[-2]["posture_score"])

def average_risk_duration(rows: list[dict[str, str]]) -> float:
    values = [float(row["avg_risk_duration_sec"]) for row in rows if str(row.get("avg_risk_duration_sec", "")).strip()]
    return round(mean(values), 1) if values else 0


def penalty_breakdown(row: dict[str, str]) -> list[tuple[str, float]]:
    return [
        ("목 굴곡", int(row["neck_risk"]) * 1.5),
        ("허리 굽힘", int(row["back_risk"]) * 1.5),
        ("어깨 비대칭", int(row["shoulder_risk"]) * 1.0),
        ("핸드피스 각도", int(row["handpiece_deviation"]) * 1.0),
        ("평균 지속시간", float(row["avg_risk_duration_sec"]) * 0.1),
    ]


def penalty_detail_lines(row: dict[str, str]) -> list[str]:
    details = [
        ("목 굴곡", int(row["neck_risk"]), "회", int(row["neck_risk"]) * 1.5),
        ("허리 굽힘", int(row["back_risk"]), "회", int(row["back_risk"]) * 1.5),
        ("어깨 비대칭", int(row["shoulder_risk"]), "회", int(row["shoulder_risk"]) * 1.0),
        ("핸드피스 각도 이탈", int(row["handpiece_deviation"]), "회", int(row["handpiece_deviation"]) * 1.0),
        ("평균 위험 지속시간", float(row["avg_risk_duration_sec"]), "초", float(row["avg_risk_duration_sec"]) * 0.1),
    ]
    return [
        f"{label} {value:g}{unit}로 {penalty:g}점 감점"
        for label, value, unit, penalty in details
        if penalty > 0
    ]


def latest_focus_items(row: dict[str, str], limit: int = 2) -> list[tuple[str, int]]:
    values = [
        ("목 굴곡", int(row["neck_risk"])),
        ("허리 굽힘", int(row["back_risk"])),
        ("어깨 비대칭", int(row["shoulder_risk"])),
        ("핸드피스 각도", int(row["handpiece_deviation"])),
    ]
    return sorted(values, key=lambda item: item[1], reverse=True)[:limit]


def feedback_action(label: str) -> str:
    actions = {
        "목 굴곡": "시야 확보 전에 체어 높이와 미러 각도 먼저 조정",
        "허리 굽힘": "상체를 숙이기보다 환자 위치를 몸 쪽으로 이동",
        "어깨 비대칭": "양 팔꿈치 높이를 맞추고 술자 의자 위치 재조정",
        "핸드피스 각도 이탈": "핸드피스 진입각을 고정한 뒤 손목 보정 최소화",
        "평균 위험 지속시간": "위험 자세가 감지되면 5초 안에 자세 리셋",
    }
    return actions.get(label, "다음 세션에서 해당 항목을 우선 점검")


def generate_insights(rows: list[dict[str, str]]) -> list[str]:
    if not rows:
        return []
    risk_name, risk_count = top_risk(rows)
    weak_region, weak_region_score = weakest_group(rows, "region")
    weak_class, weak_class_score = weakest_group(rows, "cavity_class")
    delta = recent_delta(rows)
    latest = sorted_sessions(rows)[-1]
    latest_score = float(latest["posture_score"])

    trend_text = "최근 세션 점수가 직전보다 개선되었습니다." if delta > 0 else "최근 세션 점수가 직전보다 낮아졌습니다."
    if delta == 0:
        trend_text = "최근 세션 점수는 직전과 동일합니다."

    return [
        f"{trend_text} 변화폭은 {format_signed_score(delta)}점입니다.",
        f"누적 위험 이벤트 중 '{risk_name}'이 {risk_count}회로 가장 많습니다.",
        f"평균 점수가 가장 낮은 부위는 {weak_region}({format_score(weak_region_score)}점)입니다.",
        f"와동 급수 기준으로는 Class {weak_class}({format_score(weak_class_score)}점)를 우선 점검하면 좋습니다.",
        f"다음 세션 목표는 최근 점수 {format_score(latest_score)}점에서 {format_score(min(100, latest_score + 5))}점 이상입니다.",
    ]


def render_score_gauge(st, row: dict[str, str]) -> None:
    score = float(row["posture_score"])
    session_date = row["date"]
    color = score_color(score)
    grade = score_grade(score)
    total_penalty = round(max(0.0, 100.0 - score), 1)
    components = penalty_breakdown(row)
    penalty_total = round(max(sum(value for _, value in components), 1), 1)
    penalty_segments = []
    penalty_items = []
    for label, value in sorted(components, key=lambda item: item[1], reverse=True):
        width = max(3, value / penalty_total * 100)
        penalty_segments.append(
            f'<span class="penalty-stack-segment" title="{label} -{value:g}점" style="width:{width}%;"></span>'
        )
        penalty_items.append(
            f'<div class="penalty-pill">'
            f'<span>{label}</span>'
            f'<strong>-{value:g}</strong>'
            f'</div>'
        )
    st.markdown(
        f"""
        <div class="score-hero panel">
            <div class="score-hero-main">
                <div class="latest-date">최근 세션 · {session_date}</div>
                <div class="hero-score-row">
                    <div class="score-ring" style="--score:{score}; --score-color:{color};">
                        <div class="score-inner">
                            <div class="score-number">{format_score(score)}</div>
                            <div class="score-grade-text">{grade}</div>
                        </div>
                    </div>
                    <div class="hero-copy">
                        <div class="hero-kicker">Latest posture score</div>
                        <div class="hero-title">이번 세션은 <strong style="color:{color};">{grade}</strong> 구간입니다.</div>
                        <div class="hero-meta">#{row["tooth_number"]} · Class {row["cavity_class"]} · {row["arch"]} {row["side"]} · {row["region"]}</div>
                    </div>
                </div>
            </div>
            <div class="score-hero-side">
                <div class="gauge-penalty-total">100점 기준 <strong>{total_penalty}점</strong> 감점</div>
                <div class="penalty-stack">{"".join(penalty_segments)}</div>
                <div class="gauge-penalty-list">{"".join(penalty_items)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_tiles(st, rows: list[dict[str, str]]) -> None:
    summary = dashboard_summary(rows)
    risk_name, risk_count = top_risk(rows)
    delta = recent_delta(rows)
    recent_week = rows_within_days(rows, 7)
    recent_month = rows_within_days(rows, 30)
    tiles = [
        ("전체 평균", f"{format_score(summary['average_score'])}점", f"{summary['session_count']}개 세션", "neutral"),
        ("최근 7일", average_score_label(recent_week), f"{len(recent_week)}개 세션", "good"),
        ("최근 30일", average_score_label(recent_month), f"{len(recent_month)}개 세션", "neutral"),
        ("직전 대비", f"{format_signed_score(delta)}점", "최근 변화", "down" if delta < 0 else "good"),
        ("위험 빈도", f"{risk_per_session(rows)}회/1회 실습", "세션당 평균", "warn"),
        ("최다 위험", risk_name, f"{risk_count}회 누적", "danger"),
    ]
    html = ['<div class="metric-strip">']
    for title, value, caption, tone in tiles:
        html.append(
            f'<div class="metric-tile {tone}">'
            f'<div class="tile-title">{title}</div>'
            f'<div class="tile-value">{value}</div>'
            f'<div class="tile-caption">{caption}</div>'
            f'</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_penalty_breakdown(st, row: dict[str, str]) -> None:
    score = float(row["posture_score"])
    total_penalty = round(max(0.0, 100.0 - score),1)
    components = penalty_breakdown(row)
    max_component = max([value for _, value in components] + [1])
    html = [
        '<div class="panel">',
        '<div class="panel-title">최근 세션 감점 요인</div>',
        f'<div class="penalty-total">100점 기준 <strong>{total_penalty}점</strong> 감점</div>',
    ]
    for label, value in sorted(components, key=lambda item: item[1], reverse=True):
        width = max(6, value / max_component * 100)
        html.append(
            f'<div class="penalty-row">'
            f'<div class="penalty-label"><strong>{label}</strong><span>-{value:g}점</span></div>'
            f'<div class="penalty-track"><div class="penalty-fill" style="width:{width}%;"></div></div>'
            f'</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_latest_feedback(st, row: dict[str, str]) -> None:
    score = float(row["posture_score"])
    color = score_color(score)
    components = sorted(penalty_breakdown(row), key=lambda item: item[1], reverse=True)
    top_label, top_penalty = components[0]
    feedback_cards = []
    for label, penalty in components:
        if penalty <= 0:
            continue
        count_text = f"{penalty:g}점 감점"
        if label == "평균 지속시간":
            source = f'{float(row["avg_risk_duration_sec"]):g}초'
        elif label == "핸드피스 각도":
            source = f'{int(row["handpiece_deviation"])}회'
        elif label == "목 굴곡":
            source = f'{int(row["neck_risk"])}회'
        elif label == "허리 굽힘":
            source = f'{int(row["back_risk"])}회'
        else:
            source = f'{int(row["shoulder_risk"])}회'
        feedback_cards.append(
            f'<div class="feedback-card">'
            f'<span>{label}</span>'
            f'<strong>-{count_text}</strong>'
            f'<em>{source}</em>'
            f'</div>'
        )
    st.markdown(
        f"""
        <div class="panel feedback-panel">
            <div class="feedback-head">
                <div>
                    <div class="panel-title">최근 세션 피드백</div>
                    <div class="feedback-subtitle">#{row["tooth_number"]} · Class {row["cavity_class"]} · {row["date"]}</div>
                </div>
                <span class="chip" style="background:{color};">{score_grade(score)}</span>
            </div>
            <p class="feedback-summary">{row["feedback"]}</p>
            <div class="feedback-card-grid">{"".join(feedback_cards)}</div>
            <div class="feedback-action">
                <span>다음 세션 우선 행동</span>
                <strong>{feedback_action(top_label)}</strong>
                <em>{top_label}에서 가장 큰 감점(-{top_penalty:g}점)이 발생했습니다.</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_clinical_brief(st, rows: list[dict[str, str]], latest: dict[str, str]) -> None:
    delta = recent_delta(rows)
    weak_class, weak_class_score = weakest_group(rows, "cavity_class")
    weak_region, weak_region_score = weakest_group(rows, "region")
    focus = latest_focus_items(latest)
    focus_html = "".join(
        f'<span class="focus-chip">{label} {count}회</span>'
        for label, count in focus
    )
    trend_label = "개선" if delta > 0 else "하락" if delta < 0 else "유지"
    trend_class = "good" if delta > 0 else "danger" if delta < 0 else "neutral"
    st.markdown(
        f"""
        <div class="brief-panel panel">
            <div>
                <div class="panel-title">술자용 한눈 요약</div>
                <div class="brief-sentence">
                    오늘은 <strong>{focus[0][0]}</strong>과 <strong>{focus[1][0]}</strong>을 먼저 줄이면 점수 개선 효과가 큽니다.
                </div>
                <div class="brief-chips">{focus_html}</div>
            </div>
            <div class="brief-stat {trend_class}">
                <span>직전 대비</span>
                <strong>{format_signed_score(delta)}점</strong>
                <em>{trend_label}</em>
            </div>
            <div class="brief-stat">
                <span>취약 술식</span>
                <strong>Class {weak_class}</strong>
                <em>{format_score(weak_class_score)}점</em>
            </div>
            <div class="brief-stat">
                <span>취약 부위</span>
                <strong>{weak_region}</strong>
                <em>{format_score(weak_region_score)}점</em>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight_panel(st, rows: list[dict[str, str]]) -> None:
    insights = generate_insights(rows)
    html = ['<div class="panel insight-panel"><div class="panel-title">오늘의 해석</div>']
    for insight in insights:
        html.append(f'<div class="insight-item">{insight}</div>')
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_score_trend_chart(st, rows: list[dict[str, str]]) -> None:
    ordered = sorted_sessions(rows)[-12:]
    width = 760
    height = 270
    pad_x = 44
    pad_y = 34
    plot_w = width - pad_x * 2
    plot_h = height - pad_y * 2
    count = max(1, len(ordered) - 1)
    points = []
    area_points = []
    for index, row in enumerate(ordered):
        score = float(row["posture_score"])
        x = pad_x + (plot_w * index / count if count else 0)
        y = pad_y + (100 - score) / 100 * plot_h
        points.append((x, y, score, row))
        area_points.append(f"{x:.1f},{y:.1f}")
    baseline = height - pad_y
    line_points = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in points)
    area = f"{pad_x},{baseline} " + " ".join(area_points) + f" {width - pad_x},{baseline}"
    dots = []
    labels = []
    for x, y, score, row in points:
        color = score_color(score)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5.5" fill="{color}" stroke="#ffffff" stroke-width="3"></circle>')
        labels.append(
            f'<g>'
            f'<text x="{x:.1f}" y="{max(18, y - 12):.1f}" text-anchor="middle" class="chart-score-label">{format_score(score)}</text>'
            f'<text x="{x:.1f}" y="{height - 10}" text-anchor="middle" class="chart-date-label">{row["date"][5:]}</text>'
            f'</g>'
        )
    st.markdown(
        f"""
        <div class="panel chart-panel">
            <div class="panel-header">
                <div>
                    <div class="panel-title">점수 변화 추이</div>
                    <div class="panel-subtitle">최근 {len(ordered)}회 세션 기준 · 점이 높을수록 자세 안정성이 좋음</div>
                </div>
            </div>
            <svg class="trend-svg" viewBox="0 0 {width} {height}" role="img" aria-label="세션별 자세 점수 변화">
                <line x1="{pad_x}" y1="{pad_y}" x2="{width - pad_x}" y2="{pad_y}" class="chart-guide"></line>
                <line x1="{pad_x}" y1="{pad_y + plot_h * .3:.1f}" x2="{width - pad_x}" y2="{pad_y + plot_h * .3:.1f}" class="chart-guide"></line>
                <line x1="{pad_x}" y1="{pad_y + plot_h * .5:.1f}" x2="{width - pad_x}" y2="{pad_y + plot_h * .5:.1f}" class="chart-guide"></line>
                <line x1="{pad_x}" y1="{baseline}" x2="{width - pad_x}" y2="{baseline}" class="chart-axis"></line>
                <text x="10" y="{pad_y + 4}" class="chart-y-label">100</text>
                <text x="16" y="{pad_y + plot_h * .3 + 4:.1f}" class="chart-y-label">70</text>
                <text x="16" y="{pad_y + plot_h * .5 + 4:.1f}" class="chart-y-label">50</text>
                <polygon points="{area}" class="trend-area"></polygon>
                <polyline points="{line_points}" class="trend-line"></polyline>
                {"".join(dots)}
                {"".join(labels)}
            </svg>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_breakdown(st, rows: list[dict[str, str]]) -> None:
    totals = risk_totals(rows)
    max_value = max(totals.values()) if totals else 1
    html = [
        '<div class="panel risk-panel">',
        '<div class="panel-title">위험 요인 우선순위</div>',
        '<div class="panel-subtitle">누적 횟수 기준으로 다음 실습에서 먼저 줄일 항목</div>',
    ]
    for label, value in sorted(totals.items(), key=lambda item: item[1], reverse=True):
        percent = 0 if max_value == 0 else round(value / max_value * 100)
        severity = "high" if percent >= 80 else "mid" if percent >= 55 else "low"
        html.append(
            f'<div class="risk-row">'
            f'<div class="risk-label"><strong>{label}</strong><span>{value}회</span></div>'
            f'<div class="risk-track"><div class="risk-fill {severity}" style="width:{max(8, percent)}%;"></div></div>'
            f'</div>'
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_session_timeline(st, rows: list[dict[str, str]]) -> None:
    html = ['<div class="panel"><div class="panel-title">세션별 변화 흐름</div><div class="timeline">']
    ordered = sorted_sessions(rows)
    for index, row in enumerate(ordered):
        score = float(row["posture_score"])
        color = score_color(score)
        delta = ""
        if index > 0:
            previous = float(ordered[index - 1]["posture_score"])
            delta = f"{score - previous:+d}"
        html.append(
            f'<div class="timeline-card">'
            f'<div class="timeline-date">{row["date"]}</div>'
            f'<div class="timeline-score" style="color:{color};">{format_score(score)}</div>'
            f'<div class="timeline-meta">#{row["tooth_number"]} · Class {row["cavity_class"]}</div>'
            f'<div class="timeline-delta">{delta}</div>'
            f'</div>'
        )
    html.append("</div></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_group_heatmap(
    st,
    rows: list[dict[str, str]],
    key: str,
    title: str,
    prefix: str = "",
    labels: list[str] | None = None,
) -> None:
    averages = group_average(rows, key)
    html = [f'<div class="panel"><div class="panel-title">{title}</div><div class="heat-grid">']
    display_labels = labels if labels is not None else list(averages.keys())
    for label in display_labels:
        if label not in averages:
            html.append(
                f'<div class="heat-cell heat-cell-empty">'
                f'<div class="heat-label">{prefix}{label}</div>'
                f'<div class="heat-score no-data">-</div>'
                f'<div class="heat-grade">데이터 없음</div>'
                f'</div>'
            )
            continue
        score = averages[label]
        color = score_color(round(score))
        html.append(
            f'<div class="heat-cell" style="border-color:{color};">'
            f'<div class="heat-label">{prefix}{label}</div>'
            f'<div class="heat-score" style="color:{color};">{format_score(score)}</div>'
            f'<div class="heat-grade">{score_grade(round(score))}</div>'
            f'</div>'
        )
    html.append("</div></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_bar_list(st, values: dict[str, int | float], unit: str = "") -> None:
    max_value = max(values.values()) if values else 1
    html = ['<div class="panel">']
    for label, value in values.items():
        width = 8 if max_value == 0 else max(8, min(100, float(value) / float(max_value) * 100))
        html.append(
            f'<div style="margin:.55rem 0;">'
            f'<div style="display:flex; justify-content:space-between; gap:1rem;">'
            f"<strong>{label}</strong><span>{value}{unit}</span>"
            f"</div>"
            f'<div style="height:10px; background:#e5eaf1; border-radius:999px; overflow:hidden;">'
            f'<div style="width:{width}%; height:10px; background:#075985;"></div>'
            f"</div>"
            f"</div>"
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_score_trend(st, rows: list[dict[str, str]]) -> None:
    html = ['<div class="panel">']
    for row in sorted_sessions(rows):
        score = float(row["posture_score"])
        color = score_color(score)
        html.append(
            f'<div style="margin:.65rem 0;">'
            f'<div style="display:flex; justify-content:space-between; gap:1rem;">'
            f'<strong>{row["date"]}</strong><span>{format_score(score)}점</span>'
            f"</div>"
            f'<div style="height:12px; background:#e5eaf1; border-radius:999px; overflow:hidden;">'
            f'<div style="width:{score}%; height:12px; background:{color};"></div>'
            f"</div>"
            f"</div>"
        )
    html.append("</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def render_records_table(st, rows: list[dict[str, str]]) -> None:
    headers = [
        ("date", "날짜"),
        ("tooth_number", "치아"),
        ("cavity_class", "와동"),
        ("duration_min", "시간"),
        ("posture_score", "점수"),
        ("region", "부위"),
        ("arch", "상악/하악"),
        ("feedback", "피드백"),
    ]
    html = [
        '<div class="panel" style="overflow-x:auto;">',
        '<table style="width:100%; border-collapse:collapse;">',
        "<thead><tr>",
    ]
    for _, label in headers:
        html.append(f'<th style="text-align:left; border-bottom:1px solid #c8d2de; padding:.55rem;">{label}</th>')
    html.append("</tr></thead><tbody>")
    for row in reversed(sorted_sessions(rows)):
        html.append("<tr>")
        for key, _ in headers:
            html.append(f'<td style="border-bottom:1px solid #e5eaf1; padding:.55rem;">{row[key]}</td>')
        html.append("</tr>")
    html.append("</tbody></table></div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def dashboard_summary(rows: list[dict[str, str]]) -> dict[str, int | float]:
    if not rows:
        return {
            "session_count": 0,
            "average_score": 0,
            "latest_score": 0,
            "total_risks": 0,
            "improvement": 0,
        }
    scores = score_values(rows)
    total_risks = sum(sum(numeric_values(rows, key)) for key in RISK_COLUMNS)
    return {
        "session_count": len(rows),
        "average_score": round(mean(scores), 1),
        "latest_score": scores[-1],
        "total_risks": total_risks,
        "improvement": scores[-1] - scores[0] if len(scores) >= 2 else 0,
    }


def inject_design(st) -> None:
    st.markdown(
        """
        <style>
        .stApp { background: #f3f6fa; color: #0b1220; }
        .block-container { max-width: 1180px; padding-top: 2rem; }
        h1, h2, h3, p, label, span, div { color: #0b1220; }
        h1 {
            font-size: clamp(2.2rem, 5vw, 3.8rem) !important;
            line-height: 1.05 !important;
            letter-spacing: 0 !important;
        }
        div[data-baseweb="input"],
        div[data-baseweb="select"],
        div[data-baseweb="select"] > div,
        input, textarea,
        [data-testid="stDateInput"] input,
        [data-testid="stNumberInput"] input {
            background: #ffffff !important;
            color: #0b1220 !important;
        }
        div[data-baseweb="popover"],
        div[data-baseweb="menu"],
        div[role="menu"],
        ul[role="listbox"],
        li[role="option"],
        div[role="menuitem"],
        button[role="menuitem"] {
            background: #ffffff !important;
            color: #0b1220 !important;
        }
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"],
        div[role="menuitem"]:hover,
        button[role="menuitem"]:hover {
            background: #e8f3ff !important;
            color: #0b1220 !important;
        }
        .panel {
            background: #ffffff;
            border: 1px solid #c8d2de;
            border-radius: 8px;
            padding: 1rem;
            margin: .5rem 0 1rem;
        }
        .panel-title {
            font-weight: 800;
            font-size: 1rem;
            margin-bottom: .7rem;
        }
        .panel-header {
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
            margin-bottom: .6rem;
        }
        .panel-subtitle {
            color: #64748b;
            font-size: .86rem;
            font-weight: 650;
            margin-top: -.3rem;
        }
        .score {
            font-size: 4rem;
            font-weight: 800;
            line-height: 1;
        }
        .chip {
            display: inline-block;
            color: white;
            border-radius: 999px;
            padding: .3rem .7rem;
            font-weight: 700;
        }
        .score-hero {
            display: grid;
            grid-template-columns: minmax(0, 1.35fr) minmax(300px, .9fr);
            gap: 1.4rem;
            align-items: center;
            padding: 1.25rem;
            border-color: #b8c6d8;
            box-shadow: 0 12px 32px rgba(15, 23, 42, .06);
        }
        .score-hero-main,
        .score-hero-side {
            min-width: 0;
        }
        .hero-score-row {
            display: flex;
            align-items: center;
            gap: 1.2rem;
        }
        .score-ring {
            width: 176px;
            height: 176px;
            border-radius: 999px;
            background:
                conic-gradient(var(--score-color) calc(var(--score) * 1%), #e5eaf1 0);
            display: grid;
            place-items: center;
            box-shadow: inset 0 0 0 1px rgba(15, 23, 42, .06);
            flex: 0 0 auto;
        }
        .score-inner {
            width: 128px;
            height: 128px;
            border-radius: 999px;
            background: #ffffff;
            display: grid;
            place-items: center;
            align-content: center;
            border: 1px solid #d7dee8;
        }
        .score-number {
            font-size: 3rem;
            line-height: 1;
            font-weight: 850;
            color: #0b1220;
        }
        .score-grade-text {
            margin-top: .35rem;
            font-weight: 800;
        }
        .hero-kicker {
            color: #64748b;
            font-size: .82rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: .04em;
        }
        .hero-title {
            margin-top: .35rem;
            font-size: 1.6rem;
            line-height: 1.22;
            font-weight: 850;
        }
        .hero-title strong {
            font-weight: 900;
        }
        .hero-meta {
            margin-top: .55rem;
            color: #435166;
            font-weight: 700;
        }
        .latest-date {
            display: inline-block;
            width: fit-content;
            margin-bottom: .25rem;
            padding: .35rem .65rem;
            border-radius: 999px;
            background: #e8f3ff;
            color: #075985;
            font-weight: 850;
        }
        .dot {
            display: inline-block;
            width: .7rem;
            height: .7rem;
            border-radius: 999px;
            margin-right: .45rem;
        }
        .stable { background: #047857; }
        .caution { background: #075985; }
        .improve { background: #92400e; }
        .danger { background: #b91c1c; }
        .gauge-penalty-total {
            color: #435166;
            font-weight: 750;
            margin: .15rem 0 .25rem;
        }
        .gauge-penalty-total strong {
            color: #b91c1c;
            font-size: 1.15rem;
        }
        .penalty-stack {
            display: flex;
            height: 16px;
            overflow: hidden;
            border-radius: 999px;
            background: #e5eaf1;
            margin: .65rem 0 .75rem;
            border: 1px solid #d7dee8;
        }
        .penalty-stack-segment {
            display: block;
            height: 100%;
            background: #b91c1c;
            border-right: 2px solid #ffffff;
        }
        .penalty-stack-segment:nth-child(2) { background: #dc2626; }
        .penalty-stack-segment:nth-child(3) { background: #ef4444; }
        .penalty-stack-segment:nth-child(4) { background: #f97316; }
        .penalty-stack-segment:nth-child(5) { background: #f59e0b; }
        .gauge-penalty-list {
            display: flex;
            flex-wrap: wrap;
            gap: .45rem;
        }
        .penalty-pill {
            display: inline-flex;
            gap: .35rem;
            align-items: center;
            padding: .32rem .55rem;
            border-radius: 999px;
            background: #f8fafc;
            border: 1px solid #d7dee8;
            font-size: .82rem;
            font-weight: 750;
        }
        .penalty-pill strong {
            color: #b91c1c;
        }
        .metric-strip {
            display: grid;
            grid-template-columns: repeat(6, minmax(0, 1fr));
            gap: .75rem;
            margin: .25rem 0 1rem;
        }
        .metric-tile {
            background: #ffffff;
            border: 1px solid #c8d2de;
            border-radius: 8px;
            padding: .82rem .88rem;
            min-height: 96px;
            border-top: 4px solid #94a3b8;
        }
        .metric-tile.good { border-top-color: #047857; }
        .metric-tile.warn { border-top-color: #b7791f; }
        .metric-tile.danger,
        .metric-tile.down { border-top-color: #b91c1c; }
        .tile-title {
            font-size: .86rem;
            color: #435166;
            font-weight: 750;
        }
        .tile-value {
            font-size: 1.45rem;
            font-weight: 850;
            margin-top: .35rem;
            word-break: keep-all;
        }
        .tile-caption {
            font-size: .86rem;
            color: #435166;
            margin-top: .25rem;
        }
        .penalty-total {
            margin-bottom: .8rem;
            color: #435166;
            font-weight: 700;
        }
        .penalty-total strong {
            color: #b91c1c;
            font-size: 1.2rem;
        }
        .penalty-row {
            margin: .7rem 0;
        }
        .penalty-label {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: .32rem;
        }
        .penalty-label span {
            color: #b91c1c;
            font-weight: 850;
        }
        .penalty-track {
            height: 12px;
            background: #e5eaf1;
            border-radius: 999px;
            overflow: hidden;
        }
        .penalty-fill {
            height: 12px;
            border-radius: 999px;
            background: #b91c1c;
        }
        .feedback-detail {
            margin-top: .85rem;
            padding: .75rem;
            background: #f8fafc;
            border: 1px solid #d7dee8;
            border-radius: 8px;
            color: #263244;
            line-height: 1.55;
            font-weight: 650;
        }
        .feedback-panel {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
        }
        .feedback-head {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            gap: .75rem;
            margin-bottom: .7rem;
        }
        .feedback-subtitle {
            color: #64748b;
            font-size: .84rem;
            font-weight: 700;
            margin-top: -.35rem;
        }
        .feedback-summary {
            margin: .55rem 0 .85rem;
            line-height: 1.55;
            font-weight: 650;
            color: #263244;
        }
        .feedback-card-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: .55rem;
        }
        .feedback-card {
            background: #ffffff;
            border: 1px solid #d7dee8;
            border-radius: 8px;
            padding: .7rem;
            min-height: 86px;
            border-left: 4px solid #b91c1c;
        }
        .feedback-card span,
        .feedback-card em {
            display: block;
            color: #64748b;
            font-size: .82rem;
            font-style: normal;
            font-weight: 750;
        }
        .feedback-card strong {
            display: block;
            margin: .18rem 0;
            color: #b91c1c;
            font-size: 1.15rem;
            line-height: 1.1;
            font-weight: 900;
        }
        .feedback-action {
            margin-top: .75rem;
            padding: .85rem;
            border-radius: 8px;
            background: #ecfdf5;
            border: 1px solid #a7f3d0;
        }
        .feedback-action span,
        .feedback-action em {
            display: block;
            color: #047857;
            font-size: .82rem;
            font-style: normal;
            font-weight: 800;
        }
        .feedback-action strong {
            display: block;
            margin: .25rem 0;
            color: #064e3b;
            font-size: 1rem;
            line-height: 1.35;
            font-weight: 900;
        }
        .brief-panel {
            display: grid;
            grid-template-columns: minmax(0, 1.3fr) repeat(3, minmax(130px, .6fr));
            gap: .85rem;
            align-items: stretch;
            background: #0f172a;
            border-color: #0f172a;
        }
        .brief-panel .panel-title,
        .brief-panel strong,
        .brief-panel div {
            color: #ffffff;
        }
        .brief-sentence {
            font-size: 1.05rem;
            line-height: 1.5;
            font-weight: 700;
        }
        .brief-chips {
            display: flex;
            flex-wrap: wrap;
            gap: .45rem;
            margin-top: .8rem;
        }
        .focus-chip {
            color: #e0f2fe !important;
            background: rgba(14, 165, 233, .18);
            border: 1px solid rgba(125, 211, 252, .35);
            border-radius: 999px;
            padding: .3rem .55rem;
            font-weight: 800;
            font-size: .84rem;
        }
        .brief-stat {
            background: rgba(255, 255, 255, .08);
            border: 1px solid rgba(255, 255, 255, .14);
            border-radius: 8px;
            padding: .8rem;
        }
        .brief-stat span,
        .brief-stat em {
            display: block;
            color: #cbd5e1 !important;
            font-style: normal;
            font-weight: 700;
            font-size: .82rem;
        }
        .brief-stat strong {
            display: block;
            margin: .28rem 0;
            font-size: 1.25rem;
            line-height: 1.15;
        }
        .brief-stat.good strong { color: #86efac !important; }
        .brief-stat.danger strong { color: #fca5a5 !important; }
        .insight-panel {
            background: #fffaf0;
            border-color: #e7c98d;
        }
        .insight-item {
            padding: .55rem .7rem;
            border-left: 4px solid #b7791f;
            background: #ffffff;
            margin: .55rem 0;
            border-radius: 6px;
            font-weight: 620;
        }
        .chart-panel {
            overflow: hidden;
        }
        .trend-svg {
            width: 100%;
            height: auto;
            display: block;
        }
        .chart-guide {
            stroke: #e5eaf1;
            stroke-width: 1;
        }
        .chart-axis {
            stroke: #cbd5e1;
            stroke-width: 1.2;
        }
        .trend-area {
            fill: rgba(14, 116, 144, .08);
        }
        .trend-line {
            fill: none;
            stroke: #0f766e;
            stroke-width: 4;
            stroke-linecap: round;
            stroke-linejoin: round;
        }
        .chart-score-label {
            fill: #0b1220;
            font-size: 18px;
            font-weight: 850;
        }
        .chart-date-label,
        .chart-y-label {
            fill: #64748b;
            font-size: 13px;
            font-weight: 700;
        }
        .risk-row {
            margin: .8rem 0;
        }
        .risk-label {
            display: flex;
            justify-content: space-between;
            gap: 1rem;
            margin-bottom: .35rem;
        }
        .risk-track {
            height: 14px;
            background: #e5eaf1;
            border-radius: 999px;
            overflow: hidden;
        }
        .risk-fill {
            height: 14px;
            border-radius: 999px;
        }
        .risk-fill.high { background: #b91c1c; }
        .risk-fill.mid { background: #b7791f; }
        .risk-fill.low { background: #075985; }
        .timeline {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: .75rem;
        }
        .timeline-card {
            border: 1px solid #d7dee8;
            border-radius: 8px;
            padding: .75rem;
            background: #f8fafc;
        }
        .timeline-date {
            font-size: .82rem;
            color: #435166;
            font-weight: 700;
        }
        .timeline-score {
            font-size: 2rem;
            font-weight: 850;
            line-height: 1.1;
            margin-top: .25rem;
        }
        .timeline-meta,
        .timeline-delta {
            color: #435166;
            font-size: .86rem;
            font-weight: 650;
        }
        .heat-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
            gap: .7rem;
        }
        .heat-cell {
            border: 2px solid #c8d2de;
            border-radius: 8px;
            padding: .8rem;
            background: #ffffff;
        }
        .heat-cell-empty {
            border-style: dashed;
            background: #f8fafc;
        }
        .heat-label {
            font-weight: 800;
            color: #435166;
        }
        .heat-score {
            font-size: 1.75rem;
            line-height: 1.1;
            font-weight: 850;
            margin-top: .25rem;
        }
        .heat-score.no-data {
            color: #94a3b8;
        }
        .heat-grade {
            color: #435166;
            font-size: .86rem;
            font-weight: 700;
        }
        @media (max-width: 980px) {
            .score-hero,
            .brief-panel {
                grid-template-columns: 1fr;
            }
            .metric-strip {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 640px) {
            .hero-score-row {
                flex-direction: column;
                align-items: flex-start;
            }
            .metric-strip {
                grid-template-columns: 1fr;
            }
            .feedback-card-grid {
                grid-template-columns: 1fr;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def run_tests() -> None:
    assert classify_tooth(16)["region"] == "구치부"
    assert classify_tooth(31)["region"] == "전치부"
    assert calculate_posture_score(6, 4, 3, 7, 8.0) == 74.2
    assert score_grade(86) == "안정"
    print("All tests passed.")


def run_streamlit_app() -> None:
    try:
        import streamlit as st
    except ModuleNotFoundError as error:
        print(f"'{error.name}' 패키지가 설치되어 있지 않습니다.")
        print("python3 -m pip install -r requirements.txt")
        return

    st.set_page_config(page_title="Ergo Dashboard", layout="wide")
    inject_design(st)
    seed_sample_data()

    rows = load_sessions()

    st.title("Ergo Dashboard")
    st.caption("치과 술식 자세 분석 결과를 세션별로 기록하고 누적 추세를 확인하는 대시보드")

    tab_dashboard, tab_input, tab_records, tab_analysis = st.tabs(
        ["대시보드", "세션 입력", "누적 기록", "분석"]
    )

    with tab_dashboard:
        if not rows:
            st.info("아직 저장된 세션이 없습니다.")
        else:
            latest = sorted_sessions(rows)[-1]
            latest_score = float(latest["posture_score"])
            color = score_color(latest_score)

            render_score_gauge(st, latest)
            render_metric_tiles(st, rows)
            render_clinical_brief(st, rows, latest)

            chart_left, chart_right = st.columns([1.55, .95])
            with chart_left:
                render_score_trend_chart(st, rows)
            with chart_right:
                render_risk_breakdown(st, rows)
                render_latest_feedback(st, latest)

            render_insight_panel(st, rows)

    with tab_input:
        
        st.subheader("새 실습 세션 기록")
        st.caption("자세 안정성 점수는 위험 이벤트와 평균 지속시간을 기준으로 자동 계산됩니다.")

        col1, col2, col3 = st.columns(3)
        session_date = col1.date_input("실습 날짜", value=date.today())
        tooth_number = col2.number_input("치아 번호(FDI)", min_value=11, max_value=48, value=16)
        cavity_class = col3.selectbox(
            "와동 급수",
            options=[1, 2, 3, 4, 5],
            format_func=cavity_label,
        )

        col4, col5 = st.columns(2)
        duration_min = col4.number_input("실습 시간(분)", min_value=1, max_value=240, value=40)
        avg_risk_duration_sec = col5.number_input(
            "평균 위험 지속시간(초)",
            min_value=0.0,
            max_value=120.0,
            value=8.0,
            step=0.5,
        )

        st.markdown("##### 위험 이벤트 횟수")
        r1, r2, r3, r4 = st.columns(4)
        neck_risk = r1.number_input("목 굴곡", min_value=0, value=5)
        back_risk = r2.number_input("허리 굽힘", min_value=0, value=4)
        shoulder_risk = r3.number_input("어깨 비대칭", min_value=0, value=3)
        handpiece_deviation = r4.number_input("핸드피스 각도 이탈", min_value=0, value=5)

        calculated_score = calculate_posture_score(
            int(neck_risk),
            int(back_risk),
            int(shoulder_risk),
            int(handpiece_deviation),
            float(avg_risk_duration_sec),
        )

        score_color_value = score_color(calculated_score)
        score_grade_value = score_grade(calculated_score)

        st.markdown(
            (
                f'<div class="panel">'
                f'<div style="font-size:1rem; font-weight:700;">자동 계산 자세 안정성 점수</div>'
                f'<div style="display:flex; align-items:baseline; gap:0.45rem; margin-top:0.6rem;">'
                f'<strong style="font-size:1.8rem; color:{score_color_value};">'
                f'{format_score(calculated_score)}점'
                f'</strong>'
                f'<span style="font-size:1.1rem; font-weight:700; color:{score_color_value};">'
                f'{score_grade_value}'
                f'</span>'
                f'</div>'
                f'</div>'
            ),
            unsafe_allow_html=True,
)
        # st.markdown(
        #     f"""
        #     <div class="panel">
        #         자동 계산 자세 안정성 점수<br>
        #         <strong style="font-size:1.8rem; color:{score_color(calculated_score)};">
        #             {format_score(calculated_score)}점
        #         </strong>
               
        #         <span style="font-weight:700; color:{score_color(calculated_score)};">{score_grade(calculated_score)}</span>
        #     </div>
        #     """,
        #     unsafe_allow_html=True,
        # )

        st.caption(
            "공식: 100 - 목 굴곡x1.5 - 허리 굽힘x1.5 - 어깨 비대칭x1.0 "
            "- 핸드피스 각도 이탈x1.0 - 평균 위험 지속시간x0.1"
        )

        if st.button("세션 저장"):
            try:
                session = make_session(
                    session_date,
                    int(tooth_number),
                    int(cavity_class),
                    int(duration_min),
                    float(avg_risk_duration_sec),
                    int(neck_risk),
                    int(back_risk),
                    int(shoulder_risk),
                    int(handpiece_deviation),
                )
                save_session(session)
                st.success("세션 기록이 저장되었습니다.")
                st.json(asdict(session))
            except ValueError as error:
                st.error(str(error))
        

    with tab_records:
        st.subheader("누적 세션 기록")
        if not rows:
            st.info("저장된 기록이 없습니다.")
        else:
            render_records_table(st, rows)

    with tab_analysis:
        st.subheader("누적 분석")
        if not rows:
            st.info("분석할 기록이 없습니다.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                render_group_heatmap(
                    st,
                    rows,
                    "cavity_class",
                    "와동 급수별 평균 점수",
                    "Class ",
                    labels=["1", "2", "3", "4", "5"],
                )
                render_group_heatmap(st, rows, "region", "전치부/구치부 평균 점수")
            with col2:
                render_group_heatmap(st, rows, "arch", "상악/하악 평균 점수")
                render_group_heatmap(st, rows, "tooth_group", "번호대별 평균 점수")
            render_risk_breakdown(st, rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if args.test:
        run_tests()
        return
    run_streamlit_app()


if __name__ == "__main__":
    main()
