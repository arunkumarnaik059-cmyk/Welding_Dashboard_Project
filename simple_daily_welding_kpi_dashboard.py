import io
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------
# Page setup
# ------------------------------------------------------------
st.set_page_config(page_title="Welding KPI Dashboard", layout="wide")

st.markdown(
    """
    <style>
    .block-container {padding-top: 1rem; padding-bottom: 0.5rem; max-width: 1400px;}
    h1 {font-size: 1.7rem !important; margin-bottom: 0.2rem;}
    h2, h3 {margin-top: 0.4rem;}
    div[data-testid="stMetric"] {background:#fafafa; border:1px solid #e5e7eb; padding:10px; border-radius:12px;}
    div[data-testid="stMetricLabel"] {font-size:0.82rem;}
    div[data-testid="stMetricValue"] {font-size:1.25rem;}
    .small-note {font-size:0.85rem; color:#555;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Welding Productivity Dashboard")
st.caption("Single KPI chart • Daily / hourly / machine-wise view")

# ------------------------------------------------------------
# Constants
# ------------------------------------------------------------
NEUTRAL = "#4b5563"
LIGHT_NEUTRAL = "#b8bec8"
GRID = "#e5e7eb"

# Planned wire rule updated as per current requirement
PLANNED_WIRE_KG_PER_HOUR = 2.0

RAW_REQUIRED = [
    "Machine name",
    "Created",
    "Arc time (s)",
    "Avg A (A)",
    "Avg V (V)",
    "Wire consumed (kg)",
]

FINAL_REQUIRED = [
    "Date",
    "Month",
    "Day",
    "Hour",
    "Hour Label",
    "Machine Name",
    "Arc Time seconds",
    "Arc Time minutes",
    "Arc Time hours",
    "Avg Ampere",
    "Avg Voltage",
    "Wire Consumed kg",
    "Idle Time seconds",
    "Idle Time minutes",
    "Idle Time hours",
    "Utilization %",
    "Planned Wire kg",
    "Achievement %",
]

NUMERIC_FINAL_COLS = [
    "Arc Time seconds",
    "Arc Time minutes",
    "Arc Time hours",
    "Avg Ampere",
    "Avg Voltage",
    "Wire Consumed kg",
    "Idle Time seconds",
    "Idle Time minutes",
    "Idle Time hours",
    "Utilization %",
    "Planned Wire kg",
    "Achievement %",
]

ARC_WIRE_KPI = "Total Arc Time + Wire Consumed"

KPI_OPTIONS = [
    ARC_WIRE_KPI,
    "Idle Time",
    "Avg Utilization",
    "Avg Achievement",
    "Planned vs Actual Wire",
]

VIEW_OPTIONS = [
    "Daily productivity",
    "24-hour productivity",
    "Machine-wise productivity",
]

# Showing text labels on hundreds of bars makes Plotly slow and unreadable.
MAX_CHART_TEXT_LABELS = 80


# ------------------------------------------------------------
# Data helpers
# ------------------------------------------------------------
def normalize_col_name(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_col_name(c) for c in df.columns]
    return df


def read_uploaded_table(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    """
    Read uploaded Excel/CSV/Parquet.

    Performance improvement:
    - The heavy file read is called only inside @st.cache_data.
    - Future reruns caused by filters do not read the Excel again.
    """
    lower_name = (file_name or "").lower()

    if lower_name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes)), "CSV"

    if lower_name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(file_bytes)), "Parquet"

    # Excel: choose the refined hourly sheet if available.
    bio = io.BytesIO(file_bytes)
    xls = pd.ExcelFile(bio)

    target_sheet = xls.sheet_names[0]
    for sheet in xls.sheet_names:
        if normalize_col_name(sheet).lower() in {"hourly_machine_data", "hourly machine data"}:
            target_sheet = sheet
            break

    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=target_sheet)
    return df, target_sheet


def to_datetime_any(series: pd.Series) -> pd.Series:
    """
    Convert normal datetimes and Excel serial datetimes.

    Faster and safer than trying pd.to_datetime first on everything:
    numeric Excel serial dates like 45400 are handled as Excel dates,
    not as Unix nanoseconds.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    serial_mask = numeric.between(20000, 80000, inclusive="both")

    dt = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")

    if serial_mask.any():
        dt.loc[serial_mask] = pd.to_datetime(
            numeric.loc[serial_mask],
            unit="D",
            origin="1899-12-30",
            errors="coerce",
        )

    normal_mask = ~serial_mask
    if normal_mask.any():
        dt.loc[normal_mask] = pd.to_datetime(
            series.loc[normal_mask],
            errors="coerce",
            dayfirst=False,
        )

    return dt


def clean_numeric(series: pd.Series, keep_zero_valid: bool = True) -> pd.Series:
    """
    Clean number columns:
    - blanks / null-like values -> NaN
    - -2147483648 / -2147483647 -> NaN
    - negative values -> 0
    - optional fill NaN with 0
    """
    if pd.api.types.is_numeric_dtype(series):
        cleaned = pd.to_numeric(series, errors="coerce")
    else:
        cleaned = (
            series.astype("string")
            .str.strip()
            .replace(["", "-", "NaN", "nan", "NULL", "null", "None", "none"], pd.NA)
        )
        cleaned = pd.to_numeric(cleaned, errors="coerce")

    cleaned = cleaned.replace([-2147483648, -2147483647], np.nan)
    cleaned = cleaned.mask(cleaned < 0, 0)

    if keep_zero_valid:
        return cleaned.fillna(0)

    return cleaned


def find_raw_columns(df: pd.DataFrame) -> dict[str, str]:
    """Flexible mapping for different InduSuite/export column names."""
    lowered = {c.lower(): c for c in df.columns}

    candidates = {
        "Machine name": ["machine name", "machine", "equipment", "asset"],
        "Created": ["created", "created at", "date time", "datetime", "time"],
        "Arc time (s)": ["arc time (s)", "arc time", "ark time (s)", "ark time"],
        "Avg A (A)": ["avg a (a)", "avg a", "average ampere", "avg ampere", "ampere"],
        "Avg V (V)": ["avg v (v)", "avg v", "average voltage", "avg voltage", "voltage"],
        "Wire consumed (kg)": [
            "wire consumed (kg)",
            "wire consumed",
            "wire consumption",
            "wire kg",
        ],
    }

    col_map = {}
    for standard_name, options in candidates.items():
        for option in options:
            if option in lowered:
                col_map[standard_name] = lowered[option]
                break

    missing = [c for c in RAW_REQUIRED if c not in col_map]
    if missing:
        raise ValueError(
            f"Missing required raw columns: {missing}. Available columns: {list(df.columns)}"
        )

    return col_map


def optimize_final_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory and make filtering/grouping faster."""
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["Date"])

    df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype("int16")
    df["Day"] = pd.to_numeric(df["Day"], errors="coerce").fillna(0).astype("int16")

    df["Machine Name"] = (
        df["Machine Name"]
        .astype("string")
        .str.strip()
        .replace({"": "Unknown", "nan": "Unknown", "NaN": "Unknown"})
        .fillna("Unknown")
        .astype("category")
    )

    for col in NUMERIC_FINAL_COLS:
        if col not in df.columns:
            df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0).astype("float32")

    df["Month"] = df["Date"].dt.month_name()
    df["Hour Label"] = df["Hour"].astype(str)

    return df[FINAL_REQUIRED].sort_values(["Date", "Hour", "Machine Name"]).reset_index(drop=True)


def transform_raw_to_hourly(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw InduSuite export to final hourly dataset.

    Main performance idea:
    after this function, all charts use the smaller hourly table instead
    of the original 60k+ raw rows.
    """
    df = normalize_columns(df_raw)
    col_map = find_raw_columns(df)

    machine = (
        df[col_map["Machine name"]]
        .astype("string")
        .str.strip()
        .replace({"": "Unknown", "nan": "Unknown", "NaN": "Unknown"})
        .fillna("Unknown")
    )

    created = to_datetime_any(df[col_map["Created"]])

    out = pd.DataFrame(
        {
            "Machine Name": machine,
            "Created": created,
            "Arc Time seconds": clean_numeric(df[col_map["Arc time (s)"]], keep_zero_valid=True),
            "Wire Consumed kg": clean_numeric(df[col_map["Wire consumed (kg)"]], keep_zero_valid=True),
            "Avg Ampere valid": clean_numeric(df[col_map["Avg A (A)"]], keep_zero_valid=False),
            "Avg Voltage valid": clean_numeric(df[col_map["Avg V (V)"]], keep_zero_valid=False),
        }
    )

    out = out.dropna(subset=["Created"])
    if out.empty:
        return pd.DataFrame(columns=FINAL_REQUIRED)

    # Ignore invalid/non-positive ampere and voltage values while averaging.
    out.loc[out["Avg Ampere valid"] <= 0, "Avg Ampere valid"] = np.nan
    out.loc[out["Avg Voltage valid"] <= 0, "Avg Voltage valid"] = np.nan

    out["Date"] = out["Created"].dt.normalize()
    out["Month"] = out["Date"].dt.month_name()
    out["Day"] = out["Date"].dt.day
    out["Hour"] = out["Created"].dt.hour + 1  # display hours as 1-24
    out["Machine Name"] = out["Machine Name"].astype("category")

    grouped = (
        out.groupby(["Date", "Month", "Day", "Hour", "Machine Name"], observed=True, as_index=False)
        .agg(
            **{
                "Arc Time seconds": ("Arc Time seconds", "sum"),
                "Avg Ampere": ("Avg Ampere valid", "mean"),
                "Avg Voltage": ("Avg Voltage valid", "mean"),
                "Wire Consumed kg": ("Wire Consumed kg", "sum"),
            }
        )
    )

    # Full structure: every selected date, every hour 1-24, every machine.
    dates = pd.Index(out["Date"].dropna().unique()).sort_values()
    machines = pd.Index(out["Machine Name"].astype("string").dropna().unique()).sort_values()

    base = (
        pd.MultiIndex.from_product(
            [dates, range(1, 25), machines],
            names=["Date", "Hour", "Machine Name"],
        )
        .to_frame(index=False)
    )

    base["Date"] = pd.to_datetime(base["Date"]).dt.normalize()
    base["Month"] = base["Date"].dt.month_name()
    base["Day"] = base["Date"].dt.day

    hourly = base.merge(
        grouped,
        on=["Date", "Month", "Day", "Hour", "Machine Name"],
        how="left",
    )

    for col in ["Arc Time seconds", "Avg Ampere", "Avg Voltage", "Wire Consumed kg"]:
        hourly[col] = pd.to_numeric(hourly[col], errors="coerce").fillna(0).clip(lower=0)

    hourly["Arc Time minutes"] = hourly["Arc Time seconds"] / 60
    hourly["Arc Time hours"] = hourly["Arc Time seconds"] / 3600

    hourly["Idle Time seconds"] = (3600 - hourly["Arc Time seconds"]).clip(lower=0)
    hourly["Idle Time minutes"] = hourly["Idle Time seconds"] / 60
    hourly["Idle Time hours"] = hourly["Idle Time seconds"] / 3600

    hourly["Utilization %"] = (hourly["Arc Time seconds"] / 3600 * 100).clip(0, 100)
    hourly["Planned Wire kg"] = PLANNED_WIRE_KG_PER_HOUR
    hourly["Achievement %"] = np.where(
        hourly["Planned Wire kg"] > 0,
        hourly["Wire Consumed kg"] / hourly["Planned Wire kg"] * 100,
        0,
    )
    hourly["Hour Label"] = hourly["Hour"].astype(str)

    return optimize_final_dtypes(hourly)


def standardize_refined(df_in: pd.DataFrame) -> pd.DataFrame:
    """Clean already-hourly/refined files into the same final structure."""
    df = normalize_columns(df_in)

    if "Machine" in df.columns and "Machine Name" not in df.columns:
        df["Machine Name"] = df["Machine"]

    if "Date" not in df.columns:
        raise ValueError("Refined data must contain a Date column.")

    if "Hour" not in df.columns:
        raise ValueError("Refined data must contain an Hour column.")

    if "Machine Name" not in df.columns:
        raise ValueError("Refined data must contain Machine Name or Machine column.")

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["Date"])

    df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)

    # If source uses 0-23, convert to 1-24.
    if len(df) and df["Hour"].min() == 0:
        df["Hour"] = df["Hour"] + 1

    df["Hour"] = df["Hour"].clip(1, 24)

    # Create missing calculated columns if needed.
    for col in NUMERIC_FINAL_COLS:
        if col not in df.columns:
            df[col] = 0

    for col in NUMERIC_FINAL_COLS:
        df[col] = clean_numeric(df[col], keep_zero_valid=True)

    # Enforce project rule: 2 kg per machine-hour.
    df["Planned Wire kg"] = PLANNED_WIRE_KG_PER_HOUR

    # Recalculate dependent metrics so old/refined files also follow the same logic.
    if "Arc Time seconds" in df.columns:
        df["Arc Time seconds"] = df["Arc Time seconds"].clip(lower=0)
        df["Arc Time minutes"] = df["Arc Time seconds"] / 60
        df["Arc Time hours"] = df["Arc Time seconds"] / 3600
        df["Idle Time seconds"] = (3600 - df["Arc Time seconds"]).clip(lower=0)
        df["Idle Time minutes"] = df["Idle Time seconds"] / 60
        df["Idle Time hours"] = df["Idle Time seconds"] / 3600
        df["Utilization %"] = (df["Arc Time seconds"] / 3600 * 100).clip(0, 100)

    df["Achievement %"] = np.where(
        df["Planned Wire kg"] > 0,
        df["Wire Consumed kg"] / df["Planned Wire kg"] * 100,
        0,
    )

    df["Month"] = df["Date"].dt.month_name()
    df["Day"] = df["Date"].dt.day
    df["Hour Label"] = df["Hour"].astype(str)

    return optimize_final_dtypes(df)


@st.cache_data(show_spinner="Reading and preparing dashboard data...")
def load_data_from_bytes(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """
    Cached load + clean + hourly conversion.

    This is the most important speed fix:
    Streamlit reruns on every filter change, but this function will not rerun
    unless the uploaded file changes.
    """
    df_sheet, _sheet_name = read_uploaded_table(file_bytes, file_name)
    df_sheet = normalize_columns(df_sheet)

    cols = set(df_sheet.columns)
    is_refined = (
        {"Date", "Hour", "Machine Name"}.issubset(cols)
        or {"Date", "Hour", "Machine"}.issubset(cols)
    )

    if is_refined:
        return standardize_refined(df_sheet)

    return transform_raw_to_hourly(df_sheet)


# ------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------
def format_kg(x):
    return f"{float(x or 0):.1f} kg"


def format_pct(x):
    return f"{float(x or 0):.1f}%"


def format_duration_from_seconds(seconds):
    """Return duration without seconds, like 9m or 1h 09m."""
    total_seconds = int(round(float(seconds or 0)))
    if total_seconds <= 0:
        return "0m"

    # Remove seconds from display. Round to nearest minute for manager-friendly reading.
    total_minutes = int((total_seconds + 30) // 60)
    if total_minutes <= 0:
        return "0m"

    hours, minutes = divmod(total_minutes, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m"

def duration_text_list(seconds_series, allow_labels=True):
    labels = [format_duration_from_seconds(v) for v in seconds_series]
    if not allow_labels:
        return labels, [""] * len(labels)
    return labels, [label if label != "0m" else "" for label in labels]


def arc_wire_hover_labels(seconds_series, wire_series):
    """Combined hover labels for Arc Time + Wire Consumed charts."""
    return [
        f"Arc time: {format_duration_from_seconds(sec)}<br>Wire consumed: {float(wire or 0):.1f} kg"
        for sec, wire in zip(seconds_series, wire_series)
    ]


def arc_wire_vertical_label_text(seconds_series, wire_series, allow_labels=True):
    """
    Big vertical labels displayed above each vertical bar.

    Example:
    21h 35m | 42.6 kg

    Seconds are removed for manager-friendly readability.
    """
    if not allow_labels:
        return [""] * len(seconds_series)

    labels = []
    for sec, wire in zip(seconds_series, wire_series):
        duration = format_duration_from_seconds(sec)
        wire_value = float(wire or 0)

        if duration == "0m" and wire_value <= 0:
            labels.append("")
        else:
            labels.append(f"{duration}  |  {wire_value:.1f} kg")

    return labels


def arc_wire_outside_text_list(seconds_series, wire_series, allow_labels=True):
    """Compact labels for horizontal machine-wise bars."""
    hover_labels = arc_wire_hover_labels(seconds_series, wire_series)
    if not allow_labels:
        return hover_labels, [""] * len(hover_labels)

    text_labels = []
    for sec, wire in zip(seconds_series, wire_series):
        duration = format_duration_from_seconds(sec)
        wire_value = float(wire or 0)
        if duration == "0m" and wire_value <= 0:
            text_labels.append("")
        else:
            text_labels.append(f"{duration} | {wire_value:.1f} kg")
    return hover_labels, text_labels


def add_vertical_labels_above_bars(fig, x_values, y_values, text_labels):
    """
    Add large, readable vertical annotation boxes above bars.
    This gives a clean manager-friendly label instead of small tilted text.
    """
    y_numeric = pd.to_numeric(pd.Series(y_values), errors="coerce").fillna(0).astype(float).tolist()
    positive_values = [v for v in y_numeric if v > 0]

    if not positive_values:
        return fig

    y_max = max(positive_values)
    label_gap = y_max * 0.055
    top_range = y_max * 1.55

    for x, y, label in zip(x_values, y_numeric, text_labels):
        if not label or y <= 0:
            continue

        fig.add_annotation(
            x=x,
            y=y + label_gap,
            text=label,
            showarrow=False,
            textangle=-90,
            xanchor="center",
            yanchor="bottom",
            bgcolor="white",
            bordercolor="#cbd5e1",
            borderwidth=1,
            borderpad=5,
            opacity=0.98,
            font=dict(size=11, color="#111827", family="Arial, sans-serif"),
        )

    fig.update_yaxes(range=[0, top_range])
    fig.update_layout(margin=dict(l=20, r=20, t=125, b=70))
    return fig


def add_actual_wire_vertical_labels_above_bars(
    fig,
    x_values,
    actual_values,
    text_labels,
    top_base_values=None,
    xshift=14,
):
    """
    Put actual wire labels vertically above only the Actual Wire bars.

    Planned bar values stay inside the planned bars.
    Actual bar values are shown above the actual bars in a bigger vertical box.
    """
    actual_numeric = pd.to_numeric(pd.Series(actual_values), errors="coerce").fillna(0).astype(float).tolist()

    if top_base_values is None:
        base_numeric = actual_numeric
    else:
        base_numeric = pd.to_numeric(pd.Series(top_base_values), errors="coerce").fillna(0).astype(float).tolist()

    all_positive_values = [v for v in (actual_numeric + base_numeric) if v > 0]
    actual_positive_values = [v for v in actual_numeric if v > 0]

    if not all_positive_values or not actual_positive_values:
        return fig

    max_all = max(all_positive_values)
    max_actual = max(actual_positive_values)

    label_gap = max_all * 0.035
    top_range = max(max_all * 1.18, max_actual * 1.55)

    for x, y, label in zip(x_values, actual_numeric, text_labels):
        if not label or y <= 0:
            continue

        fig.add_annotation(
            x=x,
            y=y + label_gap,
            xshift=xshift,
            text=f"<b>{label}</b>",
            showarrow=False,
            textangle=-90,
            xanchor="center",
            yanchor="bottom",
            bgcolor="white",
            bordercolor="#cbd5e1",
            borderwidth=1,
            borderpad=5,
            opacity=0.98,
            font=dict(size=10, color="#111827", family="Arial, sans-serif"),
        )

    fig.update_yaxes(range=[0, top_range])
    fig.update_layout(margin=dict(l=20, r=20, t=125, b=70))
    return fig


def kg_text_list(value_series, allow_labels=True):
    labels = [f"{float(v or 0):.2f} kg" for v in value_series]
    if not allow_labels:
        return labels, [""] * len(labels)
    return labels, [label if label != "0.00 kg" else "" for label in labels]


def pct_text_list(value_series, allow_labels=True):
    labels = [f"{float(v or 0):.1f}%" for v in value_series]
    if not allow_labels:
        return labels, [""] * len(labels)
    return labels, [label if label != "0.0%" else "" for label in labels]


# ------------------------------------------------------------
# Chart helpers
# ------------------------------------------------------------
def should_show_text_labels(row_count: int) -> bool:
    return row_count <= MAX_CHART_TEXT_LABELS


def apply_big_kg_text(fig, font_size=16):
    fig.update_traces(
        textfont=dict(size=font_size, color="#111827"),
        cliponaxis=False,
        selector=dict(type="bar"),
    )
    fig.update_layout(uniformtext_minsize=font_size, uniformtext_mode="show")
    return fig


def apply_kg_hover_and_labels(fig, value_series, label_name="Wire consumed"):
    hover_labels, text_labels = kg_text_list(
        value_series,
        allow_labels=should_show_text_labels(len(value_series)),
    )
    fig.update_traces(
        customdata=hover_labels,
        text=text_labels,
        textposition="outside",
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
        selector=dict(type="bar"),
    )
    return fig


def apply_duration_hover_and_labels(fig, seconds_series, label_name="Time"):
    hover_labels, text_labels = duration_text_list(
        seconds_series,
        allow_labels=should_show_text_labels(len(seconds_series)),
    )
    fig.update_traces(
        customdata=hover_labels,
        text=text_labels,
        textposition="outside",
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
        selector=dict(type="bar"),
    )
    return fig


def apply_duration_above_bar_labels(fig, x_values, y_values, seconds_series, label_name="Idle time"):
    """
    Show duration labels as large vertical boxes above vertical bars.

    Used for Idle Time charts so the label style matches the
    Total Arc Time + Wire Consumption chart.

    Format example: 21h 35m
    Seconds are removed by format_duration_from_seconds().
    """
    show_labels = should_show_text_labels(len(seconds_series))
    hover_labels, text_labels = duration_text_list(seconds_series, allow_labels=show_labels)

    fig.update_traces(
        customdata=hover_labels,
        text=[""] * len(hover_labels),
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
        selector=dict(type="bar"),
    )

    if show_labels:
        fig = add_vertical_labels_above_bars(
            fig,
            x_values=list(x_values),
            y_values=list(y_values),
            text_labels=text_labels,
        )
    else:
        fig.update_layout(margin=dict(l=20, r=20, t=65, b=70))

    return fig


def add_scatter_percent_labels(fig, y_values, label_name="Percentage"):
    hover_labels, text_labels = pct_text_list(
        y_values,
        allow_labels=should_show_text_labels(len(y_values)),
    )
    fig.update_traces(
        mode="lines+markers+text",
        text=text_labels,
        textposition="top center",
        customdata=hover_labels,
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
    )
    return fig


def apply_arc_time_hover_and_labels(fig, seconds_series, wire_series=None):
    """
    For Arc Time + Wire Consumed charts, show a big vertical label above each bar.
    Format: 21h 35m | 42.6 kg
    """
    show_labels = should_show_text_labels(len(seconds_series))

    if wire_series is not None:
        hover_labels = arc_wire_hover_labels(seconds_series, wire_series)
        outside_text_labels = arc_wire_vertical_label_text(
            seconds_series,
            wire_series,
            allow_labels=show_labels,
        )
        hovertemplate = "%{x}<br>%{customdata}<extra></extra>"
    else:
        hover_labels, outside_text_labels = duration_text_list(
            seconds_series,
            allow_labels=show_labels,
        )
        hovertemplate = "%{x}<br>Time: %{customdata}<extra></extra>"

    fig.update_traces(
        customdata=hover_labels,
        text=[""] * len(hover_labels),
        hovertemplate=hovertemplate,
        selector=dict(type="bar"),
    )

    if show_labels:
        trace = fig.data[0]
        fig = add_vertical_labels_above_bars(
            fig,
            x_values=list(trace.x),
            y_values=list(trace.y),
            text_labels=outside_text_labels,
        )
    else:
        fig.update_layout(margin=dict(l=20, r=20, t=65, b=70))

    return fig


def make_daily_arc_time_labels_visible(fig, row_count):
    """Give extra top space for vertical labels above bars."""
    if row_count <= MAX_CHART_TEXT_LABELS:
        fig.update_layout(margin=dict(l=20, r=20, t=125, b=70))
    else:
        fig.update_layout(margin=dict(l=20, r=20, t=65, b=70))
    return fig


def apply_neutral_layout(fig, title, y_title):
    fig.update_layout(
        title=title,
        height=430,
        margin=dict(l=20, r=20, t=55, b=35),
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=13, color="#111827"),
        xaxis=dict(showgrid=False, zeroline=False, title=""),
        yaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, title=y_title),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def force_24_hour_xaxis(fig):
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(1, 25)),
        ticktext=[str(i) for i in range(1, 25)],
        range=[0.5, 24.5],
        title_text="Hour",
    )
    return fig


def make_daily_chart(daily, kpi):
    if kpi == ARC_WIRE_KPI:
        fig = go.Figure(
            go.Bar(
                x=daily["DateLabel"],
                y=daily["Arc Time minutes"],
                marker_color=NEUTRAL,
                name="Arc time + wire consumed",
            )
        )
        fig = apply_neutral_layout(fig, "Daily productivity - Total Arc Time + Wire Consumption", "Arc Time (minutes)")
        fig = apply_arc_time_hover_and_labels(fig, daily["Arc Time seconds"], daily["Wire Consumed kg"])
        return make_daily_arc_time_labels_visible(fig, len(daily))

    if kpi == "Wire Consumed":
        fig = go.Figure(
            go.Bar(
                x=daily["DateLabel"],
                y=daily["Wire Consumed kg"],
                marker_color=NEUTRAL,
                name="Wire consumed",
            )
        )
        fig = apply_kg_hover_and_labels(fig, daily["Wire Consumed kg"], "Wire consumed")
        return apply_neutral_layout(fig, "Daily productivity - Wire consumed", "Wire Consumed (kg)")

    if kpi == "Idle Time":
        fig = go.Figure(
            go.Bar(
                x=daily["DateLabel"],
                y=daily["Idle Time minutes"],
                marker_color=NEUTRAL,
                name="Idle time",
            )
        )
        fig = apply_neutral_layout(fig, "Daily productivity - Idle time", "Idle Time (minutes)")
        fig = apply_duration_above_bar_labels(
            fig,
            x_values=daily["DateLabel"],
            y_values=daily["Idle Time minutes"],
            seconds_series=daily["Idle Time seconds"],
            label_name="Idle time",
        )
        return fig

    if kpi == "Avg Utilization":
        fig = go.Figure(
            go.Scatter(
                x=daily["DateLabel"],
                y=daily["Utilization %"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Utilization",
            )
        )
        fig = add_scatter_percent_labels(fig, daily["Utilization %"], "Utilization")
        return apply_neutral_layout(fig, "Daily productivity - Avg utilization", "Utilization (%)")

    if kpi == "Avg Achievement":
        fig = go.Figure(
            go.Scatter(
                x=daily["DateLabel"],
                y=daily["Achievement %"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Achievement",
            )
        )
        fig = add_scatter_percent_labels(fig, daily["Achievement %"], "Achievement")
        return apply_neutral_layout(fig, "Daily productivity - Avg achievement", "Achievement (%)")

    # Planned vs Actual Wire
    show_labels = should_show_text_labels(len(daily))
    planned_hover, planned_text = kg_text_list(daily["Planned Wire kg"], allow_labels=show_labels)
    actual_hover, actual_text = kg_text_list(daily["Wire Consumed kg"], allow_labels=show_labels)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=daily["DateLabel"],
            y=daily["Planned Wire kg"],
            marker_color=LIGHT_NEUTRAL,
            name="Planned wire",
            customdata=planned_hover,
            text=planned_text,
            textposition="inside",
            insidetextanchor="middle",
            textangle=-90,
            textfont=dict(size=13, color="#111827", family="Arial, sans-serif"),
            hovertemplate="%{x}<br>Planned wire: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=daily["DateLabel"],
            y=daily["Wire Consumed kg"],
            marker_color=NEUTRAL,
            name="Actual wire",
            customdata=actual_hover,
            text=[""] * len(daily),
            hovertemplate="%{x}<br>Actual wire: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        uniformtext_minsize=11,
        uniformtext_mode="show",
    )
    fig = apply_neutral_layout(fig, "Daily productivity - Planned vs actual wire", "Wire (kg)")
    if show_labels:
        fig = add_actual_wire_vertical_labels_above_bars(
            fig,
            daily["DateLabel"],
            daily["Wire Consumed kg"],
            actual_text,
            top_base_values=daily["Planned Wire kg"],
            xshift=12,
        )
    return fig


def make_machine_chart(machine, kpi):
    if kpi == ARC_WIRE_KPI:
        machine = machine.sort_values("Arc Time minutes", ascending=True)
        hover_labels, text_labels = arc_wire_outside_text_list(
            machine["Arc Time seconds"],
            machine["Wire Consumed kg"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Arc Time minutes"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Arc time + wire consumed",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>%{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise arc time + wire consumed", "")
        fig.update_xaxes(title_text="Arc Time (minutes)")
        return fig

    if kpi == "Wire Consumed":
        machine = machine.sort_values("Wire Consumed kg", ascending=True)
        hover_labels, text_labels = kg_text_list(
            machine["Wire Consumed kg"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Wire Consumed kg"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Wire consumed",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>Wire consumed: %{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise wire consumed", "")
        fig.update_xaxes(title_text="Wire Consumed (kg)")
        return fig

    if kpi == "Idle Time":
        machine = machine.sort_values("Idle Time minutes", ascending=True)
        hover_labels, text_labels = duration_text_list(
            machine["Idle Time seconds"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Idle Time minutes"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Idle time",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>Idle time: %{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise idle time", "")
        fig.update_xaxes(title_text="Idle Time (minutes)")
        return fig

    if kpi == "Avg Utilization":
        machine = machine.sort_values("Utilization %", ascending=True)
        hover_labels, text_labels = pct_text_list(
            machine["Utilization %"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Utilization %"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Utilization",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>Utilization: %{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise avg utilization", "")
        fig.update_xaxes(title_text="Utilization (%)")
        return fig

    if kpi == "Avg Achievement":
        machine = machine.sort_values("Achievement %", ascending=True)
        hover_labels, text_labels = pct_text_list(
            machine["Achievement %"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Achievement %"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Achievement",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>Achievement: %{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise avg achievement", "")
        fig.update_xaxes(title_text="Achievement (%)")
        return fig

    machine = machine.sort_values("Wire Consumed kg", ascending=True)
    show_labels = should_show_text_labels(len(machine))
    planned_hover, planned_text = kg_text_list(machine["Planned Wire kg"], allow_labels=show_labels)
    actual_hover, actual_text = kg_text_list(machine["Wire Consumed kg"], allow_labels=show_labels)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=machine["Planned Wire kg"],
            y=machine["Machine Name"],
            orientation="h",
            marker_color=LIGHT_NEUTRAL,
            name="Planned wire",
            customdata=planned_hover,
            text=planned_text,
            textposition="outside",
            hovertemplate="Machine: %{y}<br>Planned wire: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=machine["Wire Consumed kg"],
            y=machine["Machine Name"],
            orientation="h",
            marker_color=NEUTRAL,
            name="Actual wire",
            customdata=actual_hover,
            text=actual_text,
            textposition="outside",
            hovertemplate="Machine: %{y}<br>Actual wire: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    if show_labels:
        fig = apply_big_kg_text(fig, font_size=16)
    fig = apply_neutral_layout(fig, "Machine-wise planned vs actual wire", "")
    fig.update_xaxes(title_text="Wire (kg)")
    return fig


def make_hourly_chart(hourly, kpi):
    # Keep all 24 hours on the chart. The main code already merges this,
    # but this keeps the function safe if reused.
    hourly = pd.DataFrame({"Hour": list(range(1, 25))}).merge(hourly, on="Hour", how="left").fillna(0)

    if kpi == ARC_WIRE_KPI:
        fig = go.Figure(
            go.Bar(
                x=hourly["Hour"],
                y=hourly["Arc Time minutes"],
                marker_color=NEUTRAL,
                name="Arc time + wire consumed",
            )
        )
        fig = apply_neutral_layout(fig, "24-hour productivity - Total Arc Time + Wire Consumption", "Arc Time (minutes)")
        fig = apply_arc_time_hover_and_labels(fig, hourly["Arc Time seconds"], hourly["Wire Consumed kg"])
        return force_24_hour_xaxis(fig)

    if kpi == "Wire Consumed":
        fig = go.Figure(
            go.Bar(
                x=hourly["Hour"],
                y=hourly["Wire Consumed kg"],
                marker_color=NEUTRAL,
                name="Wire consumed",
            )
        )
        fig = apply_kg_hover_and_labels(fig, hourly["Wire Consumed kg"], "Wire consumed")
        fig = apply_neutral_layout(fig, "24-hour productivity - Wire consumed", "Wire Consumed (kg)")
        return force_24_hour_xaxis(fig)

    if kpi == "Idle Time":
        fig = go.Figure(
            go.Bar(
                x=hourly["Hour"],
                y=hourly["Idle Time minutes"],
                marker_color=NEUTRAL,
                name="Idle time",
            )
        )
        fig = apply_neutral_layout(fig, "24-hour productivity - Idle time", "Idle Time (minutes)")
        fig = apply_duration_above_bar_labels(
            fig,
            x_values=hourly["Hour"],
            y_values=hourly["Idle Time minutes"],
            seconds_series=hourly["Idle Time seconds"],
            label_name="Idle time",
        )
        return force_24_hour_xaxis(fig)

    if kpi == "Avg Utilization":
        fig = go.Figure(
            go.Scatter(
                x=hourly["Hour"],
                y=hourly["Utilization %"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Utilization",
            )
        )
        fig = add_scatter_percent_labels(fig, hourly["Utilization %"], "Utilization")
        fig = apply_neutral_layout(fig, "24-hour productivity - Avg utilization", "Utilization (%)")
        return force_24_hour_xaxis(fig)

    if kpi == "Avg Achievement":
        fig = go.Figure(
            go.Scatter(
                x=hourly["Hour"],
                y=hourly["Achievement %"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Achievement",
            )
        )
        fig = add_scatter_percent_labels(fig, hourly["Achievement %"], "Achievement")
        fig = apply_neutral_layout(fig, "24-hour productivity - Avg achievement", "Achievement (%)")
        return force_24_hour_xaxis(fig)

    planned_hover, planned_text = kg_text_list(hourly["Planned Wire kg"], allow_labels=True)
    actual_hover, actual_text = kg_text_list(hourly["Wire Consumed kg"], allow_labels=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=hourly["Hour"],
            y=hourly["Planned Wire kg"],
            marker_color=LIGHT_NEUTRAL,
            name="Planned wire",
            customdata=planned_hover,
            text=planned_text,
            textposition="inside",
            insidetextanchor="middle",
            textangle=-90,
            textfont=dict(size=13, color="#111827", family="Arial, sans-serif"),
            hovertemplate="Hour %{x}<br>Planned wire: %{customdata}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=hourly["Hour"],
            y=hourly["Wire Consumed kg"],
            marker_color=NEUTRAL,
            name="Actual wire",
            customdata=actual_hover,
            text=[""] * len(hourly),
            hovertemplate="Hour %{x}<br>Actual wire: %{customdata}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        uniformtext_minsize=11,
        uniformtext_mode="show",
    )
    fig = apply_neutral_layout(fig, "24-hour productivity - Planned vs actual wire", "Wire (kg)")
    fig = add_actual_wire_vertical_labels_above_bars(
        fig,
        hourly["Hour"],
        hourly["Wire Consumed kg"],
        actual_text,
        top_base_values=hourly["Planned Wire kg"],
        xshift=12,
    )
    return force_24_hour_xaxis(fig)


def aggregate_for_util(df, group_cols):
    """
    Aggregate from the already-hourly data.

    Faster improvement:
    available hours are calculated inside the same groupby instead of
    doing a second groupby.size().
    """
    grouped = (
        df.groupby(group_cols, observed=True, as_index=False)
        .agg(
            **{
                "Arc Time seconds": ("Arc Time seconds", "sum"),
                "Arc Time minutes": ("Arc Time minutes", "sum"),
                "Arc Time hours": ("Arc Time hours", "sum"),
                "Wire Consumed kg": ("Wire Consumed kg", "sum"),
                "Idle Time seconds": ("Idle Time seconds", "sum"),
                "Idle Time minutes": ("Idle Time minutes", "sum"),
                "Idle Time hours": ("Idle Time hours", "sum"),
                "Planned Wire kg": ("Planned Wire kg", "sum"),
                "Avg Ampere": ("Avg Ampere", "mean"),
                "Avg Voltage": ("Avg Voltage", "mean"),
                "Available Hours": ("Hour", "size"),
            }
        )
    )

    grouped["Utilization %"] = np.where(
        grouped["Available Hours"] > 0,
        grouped["Arc Time hours"] / grouped["Available Hours"] * 100,
        0,
    ).clip(0, 100)

    grouped["Achievement %"] = np.where(
        grouped["Planned Wire kg"] > 0,
        grouped["Wire Consumed kg"] / grouped["Planned Wire kg"] * 100,
        0,
    )

    return grouped


# ------------------------------------------------------------
# Upload
# ------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload InduSuite Excel file",
    type=["xlsx", "xls", "csv", "parquet"],
)

if uploaded_file is None:
    st.info("Upload your raw InduSuite Excel file or refined hourly file to view the dashboard.")
    st.stop()

# Read bytes once. This allows Streamlit to cache the processed result reliably.
file_bytes = uploaded_file.getvalue()

try:
    df = load_data_from_bytes(file_bytes, uploaded_file.name)
except Exception as e:
    st.error("Could not read/transform this file.")
    st.exception(e)
    st.stop()

if df.empty:
    st.warning("No valid data found after cleaning.")
    st.stop()

# ------------------------------------------------------------
# Filters
# ------------------------------------------------------------
all_dates = sorted(df["Date"].dt.date.unique())
all_machines = sorted(df["Machine Name"].astype("string").unique())

f1, f2, f3, f4 = st.columns([1.6, 1.8, 2.2, 1.8])

with f1:
    view_type = st.selectbox("Chart view", VIEW_OPTIONS)

with f2:
    selected_range = st.date_input(
        "Select date range",
        value=(all_dates[0], all_dates[-1]),
        min_value=all_dates[0],
        max_value=all_dates[-1],
    )

with f3:
    selected_machines = st.multiselect("Machines", all_machines, default=all_machines)

with f4:
    selected_kpi = st.selectbox("Select KPI", KPI_OPTIONS)

if not selected_machines:
    st.warning("Please select at least one machine.")
    st.stop()

if isinstance(selected_range, tuple):
    start_date, end_date = selected_range
else:
    start_date = end_date = selected_range

start_ts = pd.Timestamp(start_date)
end_ts = pd.Timestamp(end_date)

# Fast filtering on already-hourly data.
machine_mask = df["Machine Name"].astype("string").isin(selected_machines)
date_mask = df["Date"].between(start_ts, end_ts)
filtered = df.loc[date_mask & machine_mask]

if filtered.empty:
    st.warning("No data found for selected filters.")
    st.stop()

# ------------------------------------------------------------
# KPI cards
# ------------------------------------------------------------
total_arc_seconds = float(filtered["Arc Time seconds"].sum())
total_arc_hours = total_arc_seconds / 3600
total_wire = float(filtered["Wire Consumed kg"].sum())
total_idle_seconds = float(filtered["Idle Time seconds"].sum())
total_plan = float(filtered["Planned Wire kg"].sum())
available_hours = int(len(filtered))

avg_util = (total_arc_hours / available_hours * 100) if available_hours else 0
avg_ach = (total_wire / total_plan * 100) if total_plan else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Machines used", f"{filtered['Machine Name'].nunique()}")
k2.metric("Arc time", format_duration_from_seconds(total_arc_seconds))
k3.metric("Wire consumed", format_kg(total_wire))
k4.metric("Idle time", format_duration_from_seconds(total_idle_seconds))
k5.metric("Utilization", format_pct(avg_util))
k6.metric("Achievement", format_pct(avg_ach))

machines_used_text = ", ".join(sorted(filtered["Machine Name"].astype("string").unique()))
st.markdown(
    f"<div class='small-note'><b>Machines in current view:</b> {machines_used_text}</div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Build one chart only
# ------------------------------------------------------------
if view_type == "Daily productivity":
    daily = aggregate_for_util(filtered, ["Date"])
    daily["DateLabel"] = daily["Date"].dt.strftime("%d %b")
    fig = make_daily_chart(daily, selected_kpi)

elif view_type == "24-hour productivity":
    hourly = aggregate_for_util(filtered, ["Hour"])
    fig = make_hourly_chart(hourly, selected_kpi)

else:
    machine = aggregate_for_util(filtered, ["Machine Name"])
    machine["Machine Name"] = machine["Machine Name"].astype("string")
    fig = make_machine_chart(machine, selected_kpi)

st.plotly_chart(
    fig,
    use_container_width=True,
    config={
        "displayModeBar": False,
        "responsive": True,
    },
)

# Compact interpretation note
if selected_kpi == "Planned vs Actual Wire":
    st.caption("Planned wire is calculated as 2 kg per machine per hour. Planned values are shown inside the planned bars; actual wire values are shown vertically above the actual bars.")
elif selected_kpi == ARC_WIRE_KPI:
    st.caption("Arc Time is shown on the Y-axis in minutes. Each bar label is shown vertically above the bar as Arc Time | Wire kg. Seconds are removed for readability.")
elif selected_kpi == "Idle Time":
    st.caption("Idle Time is shown on the Y-axis in minutes. Daily and 24-hour views show bigger vertical labels above each bar. Seconds are removed for readability.")
elif view_type == "24-hour productivity":
    st.caption("Hours are shown as 1 to 24. Seconds are removed from time labels for readability.")
else:
    st.caption("The chart shows the selected KPI for the chosen date range and selected machines.")

# ------------------------------------------------------------
# Downloads
# ------------------------------------------------------------
with st.expander("Download data"):
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        data=csv,
        file_name="filtered_welding_dashboard_data.csv",
        mime="text/csv",
    )

    # Useful for speed: next time, upload this processed file instead of raw Excel.
    full_csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download processed hourly CSV",
        data=full_csv,
        file_name="processed_hourly_welding_data.csv",
        mime="text/csv",
    )

    try:
        parquet_buffer = io.BytesIO()
        df.to_parquet(parquet_buffer, index=False)
        st.download_button(
            "Download processed hourly Parquet (fastest for future upload)",
            data=parquet_buffer.getvalue(),
            file_name="processed_hourly_welding_data.parquet",
            mime="application/octet-stream",
        )
    except Exception:
        st.caption("Parquet download is unavailable because pyarrow/fastparquet is not installed.")
