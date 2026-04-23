import io
import os
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st


REQUIRED_COLUMNS = [
    "session_id",
    "session_date",
    "operator",
    "route",
    "scenario_focus",
    "weather",
    "duration_minutes",
    "clips_collected",
    "clips_missing",
    "coverage_pct",
    "clip_status",
    "incident_type",
    "target_scenarios_hit",
    "recollection_required",
]

VALID_CLIP_STATUSES = {"Pass", "Fail", "Needs Review"}
DEFAULT_DATA_PATH = "data/collection_sessions.csv"


@st.cache_data
def generate_sample_data(rows: int = 300, seed: int = 42) -> pd.DataFrame:
    """Create a realistic sample dataset for an AI data collection team."""
    rng = np.random.default_rng(seed)

    operators = [
        "A. Green",
        "B. Rivera",
        "C. Patel",
        "D. Kim",
        "E. Johnson",
        "F. Lopez",
    ]
    routes = [
        "Harlem Uptown Loop",
        "Midtown Dense Traffic",
        "Queens Night Route",
        "Brooklyn Construction Route",
        "NJ Turnpike Merge Route",
        "Airport Pickup Loop",
    ]
    scenarios = [
        "Unprotected left turn",
        "Pedestrian crossing",
        "Construction detour",
        "Lane ambiguity",
        "Cyclist interaction",
        "Highway merge",
        "Double-parked vehicle",
        "Night glare",
    ]
    weather = ["Clear", "Cloudy", "Rain", "Fog"]
    clip_statuses = ["Pass", "Fail", "Needs Review"]
    incident_types = ["None", "Sensor issue", "Route deviation", "Safety note", "System reset"]

    start_date = datetime.now() - timedelta(days=45)
    records = []

    for i in range(rows):
        session_date = start_date + timedelta(days=int(rng.integers(0, 46)))
        status = rng.choice(clip_statuses, p=[0.72, 0.13, 0.15])
        clips_missing = int(rng.integers(0, 5))

        records.append(
            {
                "session_id": f"SES-{1000 + i}",
                "session_date": session_date.date().isoformat(),
                "operator": rng.choice(operators),
                "route": rng.choice(routes),
                "scenario_focus": rng.choice(scenarios),
                "weather": rng.choice(weather, p=[0.5, 0.25, 0.2, 0.05]),
                "duration_minutes": int(rng.integers(35, 180)),
                "clips_collected": int(rng.integers(8, 55)),
                "clips_missing": clips_missing,
                "coverage_pct": round(float(rng.uniform(65, 100)), 1),
                "clip_status": status,
                "incident_type": rng.choice(incident_types, p=[0.7, 0.08, 0.1, 0.08, 0.04]),
                "target_scenarios_hit": int(rng.integers(0, 8)),
                "recollection_required": 1 if status == "Fail" or clips_missing >= 3 else 0,
            }
        )

    return pd.DataFrame(records)


def validate_columns(df: pd.DataFrame) -> None:
    """Raise a clear error if required columns are missing."""
    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")


def coerce_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize dtypes and validate value ranges."""
    validate_columns(df)
    cleaned = df.copy()

    cleaned["session_date"] = pd.to_datetime(cleaned["session_date"], errors="coerce")
    if cleaned["session_date"].isna().any():
        raise ValueError("Invalid session_date values found.")

    numeric_columns = [
        "duration_minutes",
        "clips_collected",
        "clips_missing",
        "coverage_pct",
        "target_scenarios_hit",
        "recollection_required",
    ]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
        if cleaned[column].isna().any():
            raise ValueError(f"Invalid numeric values found in {column}.")

    invalid_statuses = set(cleaned["clip_status"].astype(str)) - VALID_CLIP_STATUSES
    if invalid_statuses:
        raise ValueError(
            "Invalid clip_status values found: " + ", ".join(sorted(invalid_statuses))
        )

    cleaned["clips_collected"] = cleaned["clips_collected"].astype(int)
    cleaned["clips_missing"] = cleaned["clips_missing"].astype(int)
    cleaned["target_scenarios_hit"] = cleaned["target_scenarios_hit"].astype(int)
    cleaned["recollection_required"] = cleaned["recollection_required"].astype(int)

    return cleaned


@st.cache_data
def load_data_from_path(csv_path: str = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load from disk if available, otherwise use generated sample data."""
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_sample_data()
    return coerce_and_validate(df)


def load_uploaded_data(uploaded_file) -> pd.DataFrame:
    """Load data from a Streamlit uploaded CSV file."""
    df = pd.read_csv(uploaded_file)
    return coerce_and_validate(df)


def metric_delta(current: float, previous: float) -> str:
    if previous == 0:
        return "n/a"
    delta = ((current - previous) / previous) * 100
    return f"{delta:+.1f}%"


def filter_data(
    df: pd.DataFrame,
    start_date: Optional[datetime] = None,
    end_date: Optional[datetime] = None,
    operators: Optional[List[str]] = None,
    routes: Optional[List[str]] = None,
    statuses: Optional[List[str]] = None,
    scenarios: Optional[List[str]] = None,
) -> pd.DataFrame:
    filtered = df.copy()

    if start_date is not None:
        filtered = filtered[filtered["session_date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        filtered = filtered[filtered["session_date"] <= pd.to_datetime(end_date)]
    if operators:
        filtered = filtered[filtered["operator"].isin(operators)]
    if routes:
        filtered = filtered[filtered["route"].isin(routes)]
    if statuses:
        filtered = filtered[filtered["clip_status"].isin(statuses)]
    if scenarios:
        filtered = filtered[filtered["scenario_focus"].isin(scenarios)]

    return filtered.copy()


def compute_summary(df: pd.DataFrame) -> Dict[str, float]:
    if df.empty:
        return {
            "sessions": 0,
            "clips_total": 0,
            "pass_rate": 0.0,
            "recollect_rate": 0.0,
            "avg_coverage": 0.0,
            "incident_rate": 0.0,
        }

    return {
        "sessions": int(len(df)),
        "clips_total": int(df["clips_collected"].sum()),
        "pass_rate": float((df["clip_status"] == "Pass").mean() * 100),
        "recollect_rate": float(df["recollection_required"].mean() * 100),
        "avg_coverage": float(df["coverage_pct"].mean()),
        "incident_rate": float((df["incident_type"] != "None").mean() * 100),
    }


def build_operator_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["operator", "sessions", "clips", "pass_rate", "coverage", "incidents"]
        )

    return (
        df.groupby("operator")
        .agg(
            sessions=("session_id", "count"),
            clips=("clips_collected", "sum"),
            pass_rate=("clip_status", lambda x: (x == "Pass").mean() * 100),
            coverage=("coverage_pct", "mean"),
            incidents=("incident_type", lambda x: (x != "None").sum()),
        )
        .reset_index()
        .sort_values(["pass_rate", "clips"], ascending=[False, False])
    )


def build_route_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["route", "sessions", "coverage", "recollections"])

    return (
        df.groupby("route")
        .agg(
            sessions=("session_id", "count"),
            coverage=("coverage_pct", "mean"),
            recollections=("recollection_required", "sum"),
        )
        .reset_index()
        .sort_values("coverage", ascending=False)
    )


def build_scenario_summary(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["scenario_focus", "sessions", "clips", "pass_rate"])

    return (
        df.groupby("scenario_focus")
        .agg(
            sessions=("session_id", "count"),
            clips=("clips_collected", "sum"),
            pass_rate=("clip_status", lambda x: (x == "Pass").mean() * 100),
        )
        .reset_index()
        .sort_values("sessions", ascending=False)
    )


def build_incident_summary(df: pd.DataFrame) -> pd.DataFrame:
    incidents = df[df["incident_type"] != "None"]
    if incidents.empty:
        return pd.DataFrame(columns=["incident_type", "count"])

    return (
        incidents.groupby("incident_type")
        .agg(count=("session_id", "count"))
        .reset_index()
        .sort_values("count", ascending=False)
    )


def build_recommended_actions(summary: Dict[str, float]) -> List[str]:
    actions: List[str] = []
    if summary["pass_rate"] < 75:
        actions.append(
            "Pass rate is below 75%. Review audit criteria, recent route changes, and operator coaching needs."
        )
    if summary["recollect_rate"] > 20:
        actions.append(
            "Recollection rate is above 20%. Prioritize re-runs for routes with repeated missing or failed clips."
        )
    if summary["incident_rate"] > 18:
        actions.append(
            "Incident rate is elevated. Audit recent sessions for recurring equipment, process, or route issues."
        )
    if summary["avg_coverage"] < 80:
        actions.append(
            "Average route coverage is below 80%. Adjust shift planning or collection assignments to close coverage gaps."
        )
    if not actions:
        actions.append(
            "Performance is within target range. Continue monitoring operator pass rates and scenario coverage."
        )
    return actions


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def run_tests() -> None:
    sample = generate_sample_data(rows=10, seed=1)
    assert len(sample) == 10
    assert list(sample.columns) == REQUIRED_COLUMNS

    cleaned = coerce_and_validate(sample)
    assert pd.api.types.is_datetime64_any_dtype(cleaned["session_date"])
    assert metric_delta(110, 100) == "+10.0%"
    assert metric_delta(100, 0) == "n/a"

    chosen = cleaned["operator"].iloc[0]
    filtered = filter_data(cleaned, operators=[chosen])
    assert not filtered.empty
    assert set(filtered["operator"]) == {chosen}

    bad = sample.copy()
    bad.loc[0, "clip_status"] = "Broken"
    try:
        coerce_and_validate(bad)
        raise AssertionError("Expected invalid clip_status to raise ValueError")
    except ValueError:
        pass


def main() -> None:
    run_tests()

    st.set_page_config(page_title="AI Data Collection QA Dashboard", layout="wide")
    st.title("AI Data Collection QA Dashboard")
    st.caption(
        "Operations dashboard for tracking collection throughput, clip quality, route coverage, incidents, and operator trends."
    )

    with st.sidebar:
        st.header("Data Source")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        use_sample = st.checkbox("Use generated sample data", value=uploaded_file is None)

    try:
        if uploaded_file is not None and not use_sample:
            df = load_uploaded_data(uploaded_file)
            source_label = f"Uploaded file: {uploaded_file.name}"
        elif os.path.exists(DEFAULT_DATA_PATH) and not use_sample:
            df = load_data_from_path(DEFAULT_DATA_PATH)
            source_label = f"Local file: {DEFAULT_DATA_PATH}"
        else:
            df = coerce_and_validate(generate_sample_data())
            source_label = "Generated sample data"
    except Exception as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    st.info(f"Current data source: {source_label}")

    min_date = df["session_date"].min().date()
    max_date = df["session_date"].max().date()

    with st.sidebar:
        st.header("Filters")
        date_range = st.date_input(
            "Date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
        operator_filter = st.multiselect(
            "Operator",
            sorted(df["operator"].unique()),
            default=list(sorted(df["operator"].unique())),
        )
        route_filter = st.multiselect(
            "Route",
            sorted(df["route"].unique()),
            default=list(sorted(df["route"].unique())),
        )
        status_filter = st.multiselect(
            "Clip status",
            sorted(df["clip_status"].unique()),
            default=list(sorted(df["clip_status"].unique())),
        )
        scenario_filter = st.multiselect(
            "Scenario focus",
            sorted(df["scenario_focus"].unique()),
            default=list(sorted(df["scenario_focus"].unique())),
        )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date

    filtered = filter_data(
        df,
        start_date=start_date,
        end_date=end_date,
        operators=operator_filter,
        routes=route_filter,
        statuses=status_filter,
        scenarios=scenario_filter,
    )

    if filtered.empty:
        st.warning("No records match the current filters.")
        st.stop()

    period_days = max((end_date - start_date).days + 1, 1)
    previous_start = pd.to_datetime(start_date) - pd.Timedelta(days=period_days)
    previous_end = pd.to_datetime(start_date) - pd.Timedelta(days=1)
    previous = filter_data(
        df,
        start_date=previous_start,
        end_date=previous_end,
        operators=operator_filter,
        routes=route_filter,
        statuses=status_filter,
        scenarios=scenario_filter,
    )

    current_summary = compute_summary(filtered)
    previous_summary = compute_summary(previous)

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Sessions", f"{current_summary['sessions']}", metric_delta(current_summary["sessions"], previous_summary["sessions"]))
    m2.metric(
        "Clips Collected",
        f"{current_summary['clips_total']}",
        metric_delta(current_summary["clips_total"], previous_summary["clips_total"]),
    )
    m3.metric(
        "Pass Rate",
        f"{current_summary['pass_rate']:.1f}%",
        metric_delta(current_summary["pass_rate"], previous_summary["pass_rate"]),
    )
    m4.metric("Recollection Rate", f"{current_summary['recollect_rate']:.1f}%")
    m5.metric(
        "Avg Coverage",
        f"{current_summary['avg_coverage']:.1f}%",
        metric_delta(current_summary["avg_coverage"], previous_summary["avg_coverage"]),
    )
    m6.metric("Incident Rate", f"{current_summary['incident_rate']:.1f}%")

    st.divider()

    download_col1, download_col2 = st.columns(2)
    with download_col1:
        st.download_button(
            label="Download filtered sessions CSV",
            data=to_csv_bytes(filtered.sort_values("session_date", ascending=False)),
            file_name="filtered_sessions.csv",
            mime="text/csv",
        )
    with download_col2:
        st.download_button(
            label="Download operator scorecard CSV",
            data=to_csv_bytes(build_operator_scorecard(filtered)),
            file_name="operator_scorecard.csv",
            mime="text/csv",
        )

    left, right = st.columns((1.2, 1))

    with left:
        daily = (
            filtered.assign(session_date=filtered["session_date"].dt.date)
            .groupby("session_date")
            .agg(
                sessions=("session_id", "count"),
                clips=("clips_collected", "sum"),
                pass_rate=("clip_status", lambda x: (x == "Pass").mean() * 100),
            )
            .reset_index()
        )
        daily["session_date"] = pd.to_datetime(daily["session_date"])

        chart = (
            alt.Chart(daily)
            .mark_line(point=True)
            .encode(
                x=alt.X("session_date:T", title="Date"),
                y=alt.Y("clips:Q", title="Clips Collected"),
                tooltip=[
                    "session_date:T",
                    "sessions:Q",
                    "clips:Q",
                    alt.Tooltip("pass_rate:Q", format=".1f"),
                ],
            )
            .properties(title="Daily Collection Throughput", height=320)
        )
        st.altair_chart(chart, use_container_width=True)

    with right:
        status_counts = filtered["clip_status"].value_counts().reset_index()
        status_counts.columns = ["clip_status", "count"]
        pie = (
            alt.Chart(status_counts)
            .mark_arc(innerRadius=60)
            .encode(
                theta="count:Q",
                color="clip_status:N",
                tooltip=["clip_status:N", "count:Q"],
            )
            .properties(title="Clip Audit Outcome", height=320)
        )
        st.altair_chart(pie, use_container_width=True)

    left2, right2 = st.columns(2)

    with left2:
        operator_perf = build_operator_scorecard(filtered)
        bar = (
            alt.Chart(operator_perf)
            .mark_bar()
            .encode(
                x=alt.X("operator:N", sort="-y", title="Operator"),
                y=alt.Y("pass_rate:Q", title="Pass Rate %"),
                tooltip=[
                    "operator",
                    "sessions",
                    "clips",
                    alt.Tooltip("coverage", format=".1f"),
                    alt.Tooltip("pass_rate", format=".1f"),
                ],
            )
            .properties(title="Operator Quality Performance", height=320)
        )
        st.altair_chart(bar, use_container_width=True)

    with right2:
        routes = build_route_summary(filtered)
        route_chart = (
            alt.Chart(routes)
            .mark_bar()
            .encode(
                x=alt.X("coverage:Q", title="Average Coverage %"),
                y=alt.Y("route:N", sort="-x", title="Route"),
                tooltip=[
                    "route",
                    "sessions",
                    alt.Tooltip("coverage", format=".1f"),
                    "recollections",
                ],
            )
            .properties(title="Route Coverage", height=320)
        )
        st.altair_chart(route_chart, use_container_width=True)

    st.subheader("Scenario and Incident Insights")
    insight_left, insight_right = st.columns(2)

    with insight_left:
        st.dataframe(build_scenario_summary(filtered), use_container_width=True, hide_index=True)

    with insight_right:
        st.dataframe(build_incident_summary(filtered), use_container_width=True, hide_index=True)

    st.subheader("Session Detail Review")
    priority_only = st.toggle("Show only records needing recollection or review", value=False)
    review_df = filtered.copy()
    if priority_only:
        review_df = review_df[
            (review_df["recollection_required"] == 1)
            | (review_df["clip_status"] == "Needs Review")
        ]

    st.dataframe(
        review_df.sort_values("session_date", ascending=False),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Recommended actions")
    for action in build_recommended_actions(current_summary):
        st.write(f"- {action}")

    st.subheader("Download a sample CSV")
    sample_csv = to_csv_bytes(generate_sample_data(rows=75, seed=99))
    st.download_button(
        label="Download sample collection_sessions.csv",
        data=sample_csv,
        file_name="collection_sessions.csv",
        mime="text/csv",
    )

    st.caption(
        "Install Streamlit locally with: pip install streamlit pandas numpy altair"
    )


if __name__ == "__main__":
    main()

