import io
import re
import textwrap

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

RAW_SESSION_COUNT_COL = "Raw Session Count"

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
    RAW_SESSION_COUNT_COL,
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
    RAW_SESSION_COUNT_COL,
]

ARC_WIRE_KPI = "Total Arc Time + Wire Consumed"

KPI_OPTIONS = [
    ARC_WIRE_KPI,
    "Idle Time",
    "Avg Utilization",
    "Avg Achievement",
    "Avg Ampere",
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
# PDF summary report constants
# ------------------------------------------------------------
# These names are used only for the downloadable PDF report. The dashboard keeps
# the original machine names from the uploaded InduSuite data.
REPORT_BLUE = "#1f4e79"
REPORT_BAR = "#4b5563"
REPORT_LIGHT = "#f8fafc"
REPORT_GRID = "#e5e7eb"
REPORT_TEXT = "#111827"
REPORT_MUTED = "#6b7280"
REPORT_BORDER = "#d7dee8"
REPORT_ORANGE = "#b45309"

REPORT_MACHINE_DISPLAY_NAMES = {
    "L05C3M1(CNH)": "Line 5 Column 3 Machine 1 (CNH)",
    "L09C1M1(CTT TUBE)": "Line 9 Column 1 Machine 1 (CTT TUBE)",
    "L09C3M1(CENTER BEAM)": "Line 9 Column 3 Machine 1 (CENTER BEAM)",
    "L10C3M1(EDGE)": "Line 10 Column 3 Machine 1 (EDGE)",
    "L10C3M2(EDGE)": "Line 10 Column 3 Machine 2 (EDGE)",
    "L10C3M3(EDGE)": "Line 10 Column 3 Machine 3 (EDGE)",
    "New_Warrior_01": "New_Warrior_01",
    "New_Warrior_02": "New_Warrior_02",
    "New_Warrior_03": "New_Warrior_03",
    "New_Warrior_04": "New_Warrior_04",
    "New_Warrior_05": "New_Warrior_05",
    "Warrior Sr No 080078": "Warrior Sr No 080078",
    "Warrior Sr No 260018": "Warrior Sr No 260018",
    "Warrior Sr No 260034": "Warrior Sr No 260034",
    "Warrior Sr No 260290": "Warrior Sr No 260290",
}

DEFAULT_DEFINED_WELDING_MACHINES = list(REPORT_MACHINE_DISPLAY_NAMES.keys())



# ------------------------------------------------------------
# Data helpers
# ------------------------------------------------------------
def normalize_col_name(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip())


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [normalize_col_name(c) for c in df.columns]
    return df



def column_key(c: str) -> str:
    """Return a punctuation-insensitive key for column matching."""
    return re.sub(r"[^a-z0-9]+", "", normalize_col_name(c).lower())


def format_hour_label(hour_value) -> str:
    """Format dashboard hours as real 24-hour labels: 00, 01, ... 23."""
    try:
        hour_int = int(hour_value)
    except Exception:
        hour_int = 0
    return f"{max(0, min(23, hour_int)):02d}"


def format_hour_labels(hour_series: pd.Series) -> pd.Series:
    return pd.to_numeric(hour_series, errors="coerce").fillna(0).astype(int).map(format_hour_label)


def normalize_hour_to_0_23(hour_series: pd.Series) -> pd.Series:
    """
    Normalize refined-file hour columns to true 0-23 hours.

    Supported inputs:
    - 0..23  -> left unchanged
    - 1..24  -> converted to 0..23, where 1 means 00:00 and 24 means 23:00
    """
    hour = pd.to_numeric(hour_series, errors="coerce")
    valid = hour.dropna()

    if not valid.empty:
        min_hour = valid.min()
        max_hour = valid.max()
        has_zero = (valid == 0).any()

        # Some older/refined dashboard exports use display hours 1-24.
        # Convert them back to real clock hours for accurate hourly output.
        if not has_zero and min_hour >= 1 and max_hour <= 24:
            hour = hour - 1

    return hour.fillna(0).round().clip(0, 23).astype("int16")


def has_required_columns(df: pd.DataFrame, required: list[str]) -> bool:
    available = {column_key(c) for c in df.columns}
    return all(column_key(c) in available for c in required)


def looks_like_refined(df: pd.DataFrame) -> bool:
    cols = {normalize_col_name(c).lower() for c in df.columns}
    return (
        {"date", "hour", "machine name"}.issubset(cols)
        or {"date", "hour", "machine"}.issubset(cols)
    )


def looks_like_raw(df: pd.DataFrame) -> bool:
    try:
        find_raw_columns(df)
        return True
    except Exception:
        return False


def read_uploaded_table(file_bytes: bytes, file_name: str) -> tuple[pd.DataFrame, str]:
    """
    Read uploaded Excel/CSV/Parquet and choose the best sheet automatically.

    For Excel files:
    - Prefer a refined hourly sheet if the workbook contains one.
    - Otherwise choose the first sheet that looks like raw InduSuite session data.
    - This lets users upload the raw export directly.
    """
    lower_name = (file_name or "").lower()

    if lower_name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(file_bytes)), "CSV"

    if lower_name.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(file_bytes)), "Parquet"

    bio = io.BytesIO(file_bytes)
    xls = pd.ExcelFile(bio)

    # 1) Prefer known processed/refined hourly sheet names.
    for sheet in xls.sheet_names:
        if normalize_col_name(sheet).lower() in {"hourly_machine_data", "hourly machine data"}:
            df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet)
            return df, sheet

    # 2) Otherwise scan sheets and pick the first raw/refined table.
    # Reading only a few rows keeps this cheap while avoiding Dashboard/summary sheets.
    first_data_sheet = xls.sheet_names[0]
    for sheet in xls.sheet_names:
        preview = pd.read_excel(io.BytesIO(file_bytes), sheet_name=sheet, nrows=5)
        preview = normalize_columns(preview)
        if looks_like_raw(preview) or looks_like_refined(preview):
            first_data_sheet = sheet
            break

    df = pd.read_excel(io.BytesIO(file_bytes), sheet_name=first_data_sheet)
    return df, first_data_sheet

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
    - blanks / null-like values / dashes -> NaN
    - -2147483648 / -2147483647 -> NaN
    - commas in numbers are removed
    - negative values -> 0
    - optional fill NaN with 0
    """
    if pd.api.types.is_numeric_dtype(series):
        cleaned = pd.to_numeric(series, errors="coerce")
    else:
        cleaned = (
            series.astype("string")
            .str.strip()
            .str.replace(",", "", regex=False)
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
    keyed = {column_key(c): c for c in df.columns}

    candidates = {
        "Machine name": [
            "Machine name",
            "Machine Name",
            "Machine",
            "Equipment",
            "Asset",
            "Welding Machine",
        ],
        "Created": [
            "Created",
            "Created at",
            "Creation date",
            "Date time",
            "Datetime",
            "Timestamp",
            "Time",
            "Start time",
        ],
        "Arc time (s)": [
            "Arc time (s)",
            "Arc time seconds",
            "Arc time",
            "Ark time (s)",
            "Ark time seconds",
            "Weld time seconds",
            "Welding time seconds",
        ],
        "Avg A (A)": [
            "Avg A (A)",
            "Avg A",
            "Average A",
            "Average Ampere",
            "Avg Ampere",
            "Ampere",
            "Current",
        ],
        "Avg V (V)": [
            "Avg V (V)",
            "Avg V",
            "Average V",
            "Average Voltage",
            "Avg Voltage",
            "Voltage",
        ],
        "Wire consumed (kg)": [
            "Wire consumed (kg)",
            "Wire consumed kg",
            "Wire consumed",
            "Wire consumption kg",
            "Wire consumption",
            "Wire kg",
            "Filler consumed kg",
        ],
    }

    col_map = {}
    for standard_name, options in candidates.items():
        for option in options:
            key = column_key(option)
            if key in keyed:
                col_map[standard_name] = keyed[key]
                break

    missing = [c for c in RAW_REQUIRED if c not in col_map]
    if missing:
        raise ValueError(
            "Missing required raw columns: "
            f"{missing}. Available columns: {list(df.columns)}. "
            "Required raw file columns are Machine name, Created, Arc time (s), "
            "Avg A (A), Avg V (V), and Wire consumed (kg)."
        )

    return col_map

def optimize_final_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Reduce memory and make filtering/grouping faster."""
    df = df.copy()

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.normalize()
    df = df.dropna(subset=["Date"])

    df["Hour"] = normalize_hour_to_0_23(df["Hour"])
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
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    df[RAW_SESSION_COUNT_COL] = df[RAW_SESSION_COUNT_COL].round().astype("int32")

    float_cols = [c for c in NUMERIC_FINAL_COLS if c != RAW_SESSION_COUNT_COL]
    for col in float_cols:
        df[col] = df[col].astype("float32")

    df["Month"] = df["Date"].dt.month_name()
    df["Day"] = df["Date"].dt.day.astype("int16")
    df["Hour Label"] = format_hour_labels(df["Hour"])

    return df[FINAL_REQUIRED].sort_values(["Date", "Hour", "Machine Name"]).reset_index(drop=True)

def transform_raw_to_hourly(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw InduSuite session export to final hourly machine dataset.

    Accuracy rules used here:
    - Date/hour come directly from Created using real 0-23 clock hours.
    - Arc time and wire are summed per Date + Hour + Machine.
    - Avg Ampere/Voltage are averaged only from valid positive values; dashes/blanks are ignored.
    - A full 24-hour structure is created per Date + Machine only when that machine exists on that date.
      This avoids adding fake idle/planned hours for machines that were not present on that day.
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
    out["Hour"] = out["Created"].dt.hour.astype("int16")
    out["Hour Label"] = format_hour_labels(out["Hour"])

    grouped = (
        out.groupby(["Date", "Month", "Day", "Hour", "Hour Label", "Machine Name"], observed=True, as_index=False)
        .agg(
            **{
                "Arc Time seconds": ("Arc Time seconds", "sum"),
                "Avg Ampere": ("Avg Ampere valid", "mean"),
                "Avg Voltage": ("Avg Voltage valid", "mean"),
                "Wire Consumed kg": ("Wire Consumed kg", "sum"),
                RAW_SESSION_COUNT_COL: ("Created", "size"),
            }
        )
    )

    # Important: build 24 hours for each machine only on dates where that machine appears.
    # This matches the refined hourly sample and prevents fake idle/planned time.
    date_machine = out[["Date", "Machine Name"]].drop_duplicates().sort_values(["Date", "Machine Name"])
    hours = pd.DataFrame({"Hour": np.arange(24, dtype="int16")})
    date_machine["_join_key"] = 1
    hours["_join_key"] = 1
    base = date_machine.merge(hours, on="_join_key", how="inner").drop(columns="_join_key")

    base["Date"] = pd.to_datetime(base["Date"]).dt.normalize()
    base["Month"] = base["Date"].dt.month_name()
    base["Day"] = base["Date"].dt.day
    base["Hour Label"] = format_hour_labels(base["Hour"])

    hourly = base.merge(
        grouped,
        on=["Date", "Month", "Day", "Hour", "Hour Label", "Machine Name"],
        how="left",
    )

    for col in ["Arc Time seconds", "Avg Ampere", "Avg Voltage", "Wire Consumed kg", RAW_SESSION_COUNT_COL]:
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

    df["Hour"] = normalize_hour_to_0_23(df["Hour"])
    df["Hour Label"] = format_hour_labels(df["Hour"])

    if "Arc Time seconds" not in df.columns:
        if "Arc Time minutes" in df.columns:
            df["Arc Time seconds"] = clean_numeric(df["Arc Time minutes"]) * 60
        elif "Arc Time hours" in df.columns:
            df["Arc Time seconds"] = clean_numeric(df["Arc Time hours"]) * 3600
        else:
            df["Arc Time seconds"] = 0

    if RAW_SESSION_COUNT_COL not in df.columns:
        df[RAW_SESSION_COUNT_COL] = 0

    # Create missing calculated columns if needed.
    for col in NUMERIC_FINAL_COLS:
        if col not in df.columns:
            df[col] = 0

    for col in NUMERIC_FINAL_COLS:
        df[col] = clean_numeric(df[col], keep_zero_valid=True)

    # Enforce project rule: 2 kg per machine-hour.
    df["Planned Wire kg"] = PLANNED_WIRE_KG_PER_HOUR

    # Recalculate dependent metrics so old/refined files also follow the same logic.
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
    df["Hour Label"] = format_hour_labels(df["Hour"])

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

    if looks_like_refined(df_sheet):
        return standardize_refined(df_sheet)

    return transform_raw_to_hourly(df_sheet)


# ------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------
def safe_float(x, default=0.0):
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def format_kg(x):
    return f"{safe_float(x):.1f} kg"


def format_pct(x):
    return f"{safe_float(x):.1f}%"


def format_ampere(x):
    return f"{safe_float(x):.1f} A"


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
    labels = [format_pct(v) for v in value_series]
    if not allow_labels:
        return labels, [""] * len(labels)
    return labels, [label if label != "0.0%" else "" for label in labels]


def ampere_text_list(value_series, allow_labels=True):
    labels = [format_ampere(v) for v in value_series]
    if not allow_labels:
        return labels, [""] * len(labels)
    return labels, [label if label != "0.0 A" else "" for label in labels]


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


def apply_ampere_hover_and_labels(fig, value_series, label_name="Avg Ampere"):
    hover_labels, text_labels = ampere_text_list(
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


def add_scatter_ampere_labels(fig, y_values, label_name="Avg Ampere"):
    hover_labels, text_labels = ampere_text_list(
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
        tickvals=list(range(24)),
        ticktext=[f"{i:02d}" for i in range(24)],
        range=[-0.5, 23.5],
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

    if kpi == "Avg Ampere":
        fig = go.Figure(
            go.Scatter(
                x=daily["DateLabel"],
                y=daily["Avg Ampere"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Avg Ampere",
            )
        )
        fig = add_scatter_ampere_labels(fig, daily["Avg Ampere"], "Avg Ampere")
        return apply_neutral_layout(fig, "Daily productivity - Avg ampere", "Avg Ampere (A)")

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

    if kpi == "Avg Ampere":
        machine = machine.sort_values("Avg Ampere", ascending=True)
        hover_labels, text_labels = ampere_text_list(
            machine["Avg Ampere"],
            allow_labels=should_show_text_labels(len(machine)),
        )
        fig = go.Figure(
            go.Bar(
                x=machine["Avg Ampere"],
                y=machine["Machine Name"],
                orientation="h",
                marker_color=NEUTRAL,
                name="Avg Ampere",
                customdata=hover_labels,
                text=text_labels,
                textposition="outside",
                hovertemplate="Machine: %{y}<br>Avg Ampere: %{customdata}<extra></extra>",
            )
        )
        fig = apply_neutral_layout(fig, "Machine-wise avg ampere", "")
        fig.update_xaxes(title_text="Avg Ampere (A)")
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
    # Keep all real clock hours 00-23 on the chart. The main code already merges this,
    # but this keeps the function safe if reused.
    hourly = pd.DataFrame({"Hour": list(range(24))}).merge(hourly, on="Hour", how="left").fillna(0)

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

    if kpi == "Avg Ampere":
        fig = go.Figure(
            go.Scatter(
                x=hourly["Hour"],
                y=hourly["Avg Ampere"],
                mode="lines+markers",
                line=dict(color=NEUTRAL),
                name="Avg Ampere",
            )
        )
        fig = add_scatter_ampere_labels(fig, hourly["Avg Ampere"], "Avg Ampere")
        fig = apply_neutral_layout(fig, "24-hour productivity - Avg ampere", "Avg Ampere (A)")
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

    Avg Ampere/Voltage are averaged from positive readings only. This prevents
    generated idle/no-reading hours from diluting the real welding-current KPI.
    """
    df = df.copy()
    avg_ampere = pd.to_numeric(df["Avg Ampere"], errors="coerce")
    avg_voltage = pd.to_numeric(df["Avg Voltage"], errors="coerce")
    df["_Avg Ampere positive"] = avg_ampere.where(avg_ampere > 0)
    df["_Avg Voltage positive"] = avg_voltage.where(avg_voltage > 0)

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
                "Avg Ampere": ("_Avg Ampere positive", "mean"),
                "Avg Voltage": ("_Avg Voltage positive", "mean"),
                RAW_SESSION_COUNT_COL: (RAW_SESSION_COUNT_COL, "sum"),
                "Available Hours": ("Hour", "size"),
            }
        )
    )

    grouped[["Avg Ampere", "Avg Voltage"]] = grouped[["Avg Ampere", "Avg Voltage"]].fillna(0)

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
# PDF summary report helpers
# ------------------------------------------------------------
def machine_display_name(machine_name) -> str:
    """Return expanded machine name for the PDF report."""
    name = str(machine_name or "").strip()
    return REPORT_MACHINE_DISPLAY_NAMES.get(name, name or "Unknown")


def machine_code_name(machine_name) -> str:
    """Return compact/technical machine name for the PDF report subtitle."""
    name = str(machine_name or "").strip()
    return name or "Unknown"


def default_defined_machine_text() -> str:
    return "\n".join(DEFAULT_DEFINED_WELDING_MACHINES)


def parse_defined_machines(text: str) -> list[str]:
    """
    Parse the user-editable defined machine list for report coverage.

    Accepted formats per line:
    - L09C3M1(CENTER BEAM)
    - Line 9 Column 3 Machine 1 (CENTER BEAM) [L09C3M1(CENTER BEAM)]
    """
    if not text:
        return []

    machines: list[str] = []
    seen: set[str] = set()
    for raw_line in str(text).splitlines():
        line = raw_line.strip()
        if not line:
            continue

        bracket_match = re.search(r"\[([^\]]+)\]\s*$", line)
        machine = bracket_match.group(1).strip() if bracket_match else line
        if machine and machine not in seen:
            seen.add(machine)
            machines.append(machine)

    return machines


def sanitize_filename_part(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "report"))
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "report"


def report_date_label(report_df: pd.DataFrame) -> str:
    if report_df.empty or "Date" not in report_df.columns:
        return "No date"
    dates = sorted(pd.to_datetime(report_df["Date"], errors="coerce").dropna().dt.date.unique())
    if not dates:
        return "No date"
    if len(dates) == 1:
        return pd.Timestamp(dates[0]).strftime("%d/%m/%Y")
    return f"{pd.Timestamp(dates[0]).strftime('%d/%m/%Y')} to {pd.Timestamp(dates[-1]).strftime('%d/%m/%Y')}"


def report_file_date_label(report_df: pd.DataFrame) -> str:
    label = report_date_label(report_df)
    label = label.replace("/", "-").replace(" to ", "_to_")
    return sanitize_filename_part(label)


def build_report_machine_summary(report_df: pd.DataFrame) -> pd.DataFrame:
    """Build machine-wise report summary with positive-reading ampere averages."""
    if report_df.empty:
        return pd.DataFrame()

    summary = aggregate_for_util(report_df, ["Machine Name"])
    summary["Machine Name"] = summary["Machine Name"].astype("string")
    summary["Display Name"] = summary["Machine Name"].map(machine_display_name)
    summary["Machine Code"] = summary["Machine Name"].map(machine_code_name)
    summary["Ampere Needs Validation"] = (
        (pd.to_numeric(summary["Arc Time seconds"], errors="coerce").fillna(0) > 0)
        & (pd.to_numeric(summary["Avg Ampere"], errors="coerce").fillna(0) <= 0)
    )
    return summary


def build_report_totals(report_df: pd.DataFrame) -> dict:
    total_arc_seconds = float(pd.to_numeric(report_df["Arc Time seconds"], errors="coerce").fillna(0).sum())
    total_wire = float(pd.to_numeric(report_df["Wire Consumed kg"], errors="coerce").fillna(0).sum())
    total_idle_seconds = float(pd.to_numeric(report_df["Idle Time seconds"], errors="coerce").fillna(0).sum())
    total_plan = float(pd.to_numeric(report_df["Planned Wire kg"], errors="coerce").fillna(0).sum())
    available_hours = int(len(report_df))
    total_arc_hours = total_arc_seconds / 3600
    avg_util = (total_arc_hours / available_hours * 100) if available_hours else 0
    avg_ach = (total_wire / total_plan * 100) if total_plan else 0

    ampere = pd.to_numeric(report_df["Avg Ampere"], errors="coerce")
    ampere = ampere[ampere > 0]
    avg_ampere = float(ampere.mean()) if not ampere.empty else 0

    return {
        "machines_used": int(report_df["Machine Name"].astype("string").nunique()),
        "arc_seconds": total_arc_seconds,
        "wire_kg": total_wire,
        "idle_seconds": total_idle_seconds,
        "utilization_pct": avg_util,
        "achievement_pct": avg_ach,
        "avg_ampere": avg_ampere,
        "planned_wire_kg": total_plan,
        "available_hours": available_hours,
    }


def build_missing_machines(report_df: pd.DataFrame, defined_machines: list[str]) -> list[str]:
    visible = set(report_df["Machine Name"].astype("string").str.strip().tolist())
    missing = []
    for machine in defined_machines:
        machine = str(machine).strip()
        if machine and machine not in visible:
            missing.append(machine)
    return missing


def label_machine_with_code(machine: str) -> str:
    display = machine_display_name(machine)
    code = machine_code_name(machine)
    if display == code:
        return display
    return f"{display} [{code}]"


def _load_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:
        raise RuntimeError(
            "PDF report charts require matplotlib. Install it with: pip install matplotlib"
        ) from exc


def _save_matplotlib_fig(fig, dpi: int = 180) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buffer.seek(0)
    return buffer.getvalue()


def _short_wrap_label(label: str, width: int = 28) -> str:
    label = str(label or "")
    return "\n".join(textwrap.wrap(label, width=width, break_long_words=False)) or label


def _chart_common_cleanup(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(axis="both", labelsize=7, colors="#111827")
    ax.grid(axis="x", color=REPORT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_report_arc_wire_chart_image(summary: pd.DataFrame) -> bytes:
    """Overview chart: machine-wise arc time + wire consumption."""
    plt = _load_matplotlib()
    plot_df = summary.copy()
    plot_df = plot_df.sort_values("Arc Time minutes", ascending=True)
    if plot_df.empty:
        plot_df = pd.DataFrame({"Display Name": ["No data"], "Arc Time minutes": [0], "Arc Time seconds": [0], "Wire Consumed kg": [0]})

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    y_pos = np.arange(len(plot_df))
    values = pd.to_numeric(plot_df["Arc Time minutes"], errors="coerce").fillna(0)
    ax.barh(y_pos, values, color=REPORT_BAR, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_wrap_label(v, 28) for v in plot_df["Display Name"]], fontsize=7)
    ax.set_xlabel("Arc Time (minutes)", fontsize=8)
    ax.set_title("Machine-wise Arc Time + Wire Consumption", fontsize=12, color=REPORT_BLUE, weight="bold", pad=10)
    _chart_common_cleanup(ax)

    max_value = max(float(values.max() or 0), 1.0)
    ax.set_xlim(0, max_value * 1.28)
    for idx, row in enumerate(plot_df.itertuples(index=False)):
        minutes = safe_float(plot_df.iloc[idx]["Arc Time minutes"])
        seconds = safe_float(plot_df.iloc[idx]["Arc Time seconds"])
        wire = safe_float(plot_df.iloc[idx]["Wire Consumed kg"])
        if seconds <= 0 and wire <= 0:
            continue
        label = f"{format_duration_from_seconds(seconds)} | {wire:.1f} kg"
        ax.text(minutes + max_value * 0.012, idx, label, va="center", fontsize=7, color=REPORT_TEXT)

    fig.tight_layout(pad=1.0)
    png = _save_matplotlib_fig(fig)
    plt.close(fig)
    return png


def make_report_ampere_chart_image(summary: pd.DataFrame) -> bytes:
    """Overview chart: machine-wise positive-reading average ampere."""
    plt = _load_matplotlib()
    plot_df = summary.copy()
    plot_df = plot_df.sort_values("Avg Ampere", ascending=True)
    if plot_df.empty:
        plot_df = pd.DataFrame({"Display Name": ["No data"], "Avg Ampere": [0], "Arc Time seconds": [0]})

    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    y_pos = np.arange(len(plot_df))
    values = pd.to_numeric(plot_df["Avg Ampere"], errors="coerce").fillna(0)
    ax.barh(y_pos, values, color=REPORT_BAR, height=0.72)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([_short_wrap_label(v, 28) for v in plot_df["Display Name"]], fontsize=7)
    ax.set_xlabel("Avg Ampere (A)", fontsize=8)
    ax.set_title("Machine-wise Avg Ampere", fontsize=12, color=REPORT_BLUE, weight="bold", pad=10)
    _chart_common_cleanup(ax)

    max_value = max(300.0, float(values.max() or 0) * 1.10, 1.0)
    ax.set_xlim(0, max_value)
    for idx, row in plot_df.reset_index(drop=True).iterrows():
        amp = safe_float(row.get("Avg Ampere", 0))
        arc = safe_float(row.get("Arc Time seconds", 0))
        if amp <= 0 and arc > 0:
            label = "0.0 A - verify"
            x = max_value * 0.02
        else:
            label = f"{amp:.1f} A"
            x = amp + max_value * 0.008
        ax.text(x, idx, label, va="center", fontsize=7, color=REPORT_TEXT)

    fig.tight_layout(pad=1.0)
    png = _save_matplotlib_fig(fig)
    plt.close(fig)
    return png


def make_report_hourly_chart_image(machine_df: pd.DataFrame, display_name: str, machine_code: str) -> bytes:
    """Machine card chart: 24-hour arc-time bars with wire labels."""
    plt = _load_matplotlib()

    grouped = (
        machine_df.groupby("Hour", observed=True, as_index=False)
        .agg(
            **{
                "Arc Time seconds": ("Arc Time seconds", "sum"),
                "Arc Time minutes": ("Arc Time minutes", "sum"),
                "Wire Consumed kg": ("Wire Consumed kg", "sum"),
                "Avg Ampere": ("Avg Ampere", "mean"),
            }
        )
    )
    base = pd.DataFrame({"Hour": np.arange(24, dtype="int16")})
    hourly = base.merge(grouped, on="Hour", how="left").fillna(0)
    hourly["Hour Label"] = hourly["Hour"].map(format_hour_label)

    fig = plt.figure(figsize=(7.5, 2.55))
    header = fig.add_axes([0.00, 0.86, 1.00, 0.14])
    header.set_facecolor(REPORT_BLUE)
    header.set_xticks([])
    header.set_yticks([])
    for spine in header.spines.values():
        spine.set_visible(False)
    header.text(0.015, 0.63, display_name, color="white", fontsize=10, weight="bold", va="center")
    header.text(0.015, 0.23, machine_code, color="#dbeafe", fontsize=7, va="center")

    ax = fig.add_axes([0.075, 0.16, 0.895, 0.62])
    values = pd.to_numeric(hourly["Arc Time minutes"], errors="coerce").fillna(0)
    ax.bar(hourly["Hour"], values, color=REPORT_BAR, width=0.72)
    ax.set_xlim(-0.65, 23.65)
    max_y = max(float(values.max() or 0), 1.0)
    ax.set_ylim(0, max(max_y * 1.75, 5.0))
    ax.set_xticks(np.arange(24))
    ax.set_xticklabels(hourly["Hour Label"], fontsize=5)
    ax.set_ylabel("Arc Time (minutes)", fontsize=6)
    ax.set_xlabel("Hour", fontsize=6)
    ax.set_title("24-hour productivity - Total Arc Time + Wire Consumption", fontsize=6, loc="left", pad=4)
    ax.grid(axis="y", color=REPORT_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")
    ax.tick_params(axis="y", labelsize=5)

    for _, row in hourly.iterrows():
        seconds = safe_float(row["Arc Time seconds"])
        minutes = safe_float(row["Arc Time minutes"])
        wire = safe_float(row["Wire Consumed kg"])
        if seconds <= 0 and wire <= 0:
            continue
        label = f"{format_duration_from_seconds(seconds)} | {wire:.1f} kg"
        ax.text(
            int(row["Hour"]),
            minutes + max_y * 0.04,
            label,
            rotation=90,
            ha="center",
            va="bottom",
            fontsize=4.8,
            color=REPORT_TEXT,
            bbox=dict(boxstyle="square,pad=0.18", facecolor="white", edgecolor="#cbd5e1", linewidth=0.4),
        )

    png = _save_matplotlib_fig(fig, dpi=180)
    plt.close(fig)
    return png


def machine_report_summary_sentence(machine_row: pd.Series, machine_df: pd.DataFrame) -> str:
    arc_seconds = safe_float(machine_row.get("Arc Time seconds", 0))
    wire = safe_float(machine_row.get("Wire Consumed kg", 0))
    util = safe_float(machine_row.get("Utilization %", 0))
    avg_amp = safe_float(machine_row.get("Avg Ampere", 0))

    if arc_seconds <= 0:
        return "No arc time was recorded for this machine in the selected report period."

    active = machine_df[pd.to_numeric(machine_df["Arc Time seconds"], errors="coerce").fillna(0) > 0]
    if not active.empty:
        peak_row = active.loc[pd.to_numeric(active["Arc Time seconds"], errors="coerce").idxmax()]
        peak_hour = format_hour_label(peak_row["Hour"])
        activity_phrase = f"peak activity around hour {peak_hour}"
    else:
        activity_phrase = "activity concentrated in limited hours"

    if avg_amp <= 0:
        return f"Good arc data is visible at {format_duration_from_seconds(arc_seconds)}, but average ampere is 0.0 A and needs Indusuite/sensor validation."
    if util >= 20:
        return f"Strong performer with {format_duration_from_seconds(arc_seconds)} arc time and {wire:.1f} kg wire, with {activity_phrase}."
    if util >= 10:
        return f"Recorded {format_duration_from_seconds(arc_seconds)} arc time and {wire:.1f} kg wire, with {activity_phrase}."
    if util >= 5:
        return f"Low utilization at {util:.1f}%, with {format_duration_from_seconds(arc_seconds)} arc time and {activity_phrase}."
    return f"Critical low output with only {format_duration_from_seconds(arc_seconds)} arc time and {wire:.1f} kg wire consumption."


def build_executive_summary_lines(summary: pd.DataFrame, totals: dict) -> list[str]:
    lines = [
        f"Overall welding output reached {format_duration_from_seconds(totals['arc_seconds'])} arc time with {totals['wire_kg']:.1f} kg wire consumption."
    ]

    positive = summary[pd.to_numeric(summary["Arc Time seconds"], errors="coerce").fillna(0) > 0].copy()
    if not positive.empty:
        top = positive.sort_values("Arc Time seconds", ascending=False).iloc[0]
        lines.append(
            f"Highest arc time: {top['Display Name']} at {format_duration_from_seconds(top['Arc Time seconds'])}."
        )

        low = positive.sort_values("Arc Time seconds", ascending=True).head(2)
        if len(low) == 1:
            item = low.iloc[0]
            lines.append(f"Lowest output: {item['Display Name']} at {format_duration_from_seconds(item['Arc Time seconds'])}.")
        elif len(low) >= 2:
            first = low.iloc[0]
            second = low.iloc[1]
            lines.append(
                f"Lowest output: {first['Display Name']} at {format_duration_from_seconds(first['Arc Time seconds'])} and {second['Display Name']} at {format_duration_from_seconds(second['Arc Time seconds'])}."
            )

    ampere_issues = summary[summary["Ampere Needs Validation"]]
    if not ampere_issues.empty:
        names = ampere_issues["Display Name"].astype(str).tolist()
        if len(names) == 1:
            machine_text = names[0]
        elif len(names) == 2:
            machine_text = f"{names[0]} and {names[1]}"
        else:
            machine_text = ", ".join(names[:-1]) + f", and {names[-1]}"
        lines.append(f"Ampere data requires validation for {machine_text} because it shows 0.0 A despite arc time.")
    else:
        lines.append("Ampere readings are available for all machines that recorded arc time in this report scope.")

    return lines


def _pdf_hex(hex_value: str):
    from reportlab.lib.colors import HexColor
    return HexColor(hex_value)


def _pdf_draw_wrapped_text(c, text: str, x: float, y: float, max_width: float, font_name: str = "Helvetica", font_size: float = 8, leading: float = 10, color: str = REPORT_TEXT, max_lines: int | None = None) -> float:
    from reportlab.pdfbase.pdfmetrics import stringWidth

    c.setFillColor(_pdf_hex(color))
    c.setFont(font_name, font_size)
    lines: list[str] = []
    for paragraph in str(text or "").split("\n"):
        words = paragraph.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if stringWidth(candidate, font_name, font_size) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)

    if max_lines is not None and len(lines) > max_lines:
        lines = lines[:max_lines]
        if lines:
            lines[-1] = lines[-1].rstrip(".") + "..."

    for line in lines:
        c.drawString(x, y, line)
        y -= leading
    return y


def _pdf_draw_footer(c, page_w: float, date_label: str):
    c.setFont("Helvetica", 8)
    c.setFillColor(_pdf_hex(REPORT_MUTED))
    footer = f"Indusuite welding dashboard report | Data date: {date_label}"
    c.drawCentredString(page_w / 2, 24, footer)


def _pdf_draw_image(c, image_bytes: bytes, x: float, y: float, w: float, h: float):
    from reportlab.lib.utils import ImageReader
    image = ImageReader(io.BytesIO(image_bytes))
    c.drawImage(image, x, y, width=w, height=h, preserveAspectRatio=True, anchor="c", mask="auto")


def _pdf_metric_row(c, metrics: list[tuple[str, str]], x: float, y: float, w: float, h: float):
    col_w = w / len(metrics)
    for idx, (label, value) in enumerate(metrics):
        box_x = x + idx * col_w
        c.setFillColor(_pdf_hex(REPORT_LIGHT))
        c.setStrokeColor(_pdf_hex(REPORT_BORDER))
        c.setLineWidth(0.6)
        c.rect(box_x, y, col_w, h, stroke=1, fill=1)
        c.setFillColor(_pdf_hex(REPORT_TEXT))
        c.setFont("Helvetica", 8)
        c.drawString(box_x + 6, y + h - 17, label)
        c.setFont("Helvetica-Bold", 17)
        c.drawString(box_x + 6, y + 13, value)


def _pdf_draw_page1(c, report_df: pd.DataFrame, summary: pd.DataFrame, totals: dict, defined_machines: list[str], missing_machines: list[str], date_label: str):
    from reportlab.lib.pagesizes import A3, landscape

    page_w, page_h = landscape(A3)
    margin = 18
    header_h = 58
    metric_h = 54

    # Header
    header_y = page_h - margin - header_h
    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.rect(margin, header_y, page_w - 2 * margin, header_h, stroke=0, fill=1)
    c.setFillColor("white")
    c.setFont("Helvetica-Bold", 27)
    c.drawString(margin + 10, header_y + 30, "Welding Productivity Report")
    c.setFont("Helvetica", 10.5)
    c.drawString(margin + 10, header_y + 12, "Professional machine-wise dashboard summary with expanded machine names")
    c.setFont("Helvetica-Bold", 8)
    c.drawRightString(page_w - margin - 8, header_y + 42, "Date")
    c.setFont("Helvetica-Bold", 22)
    c.drawRightString(page_w - margin - 8, header_y + 18, date_label)

    metrics = [
        ("Machines used", f"{totals['machines_used']}"),
        ("Arc time", format_duration_from_seconds(totals["arc_seconds"])),
        ("Wire consumed", format_kg(totals["wire_kg"])),
        ("Idle time", format_duration_from_seconds(totals["idle_seconds"])),
        ("Utilization", format_pct(totals["utilization_pct"])),
        ("Achievement", format_pct(totals["achievement_pct"])),
        ("Avg Ampere", format_ampere(totals["avg_ampere"])),
    ]
    metric_y = header_y - metric_h
    _pdf_metric_row(c, metrics, margin, metric_y, page_w - 2 * margin, metric_h)

    # Executive and coverage boxes
    info_h = 140
    info_y = metric_y - 20 - info_h
    info_w = (page_w - 2 * margin) / 2

    c.setStrokeColor(_pdf_hex(REPORT_BORDER))
    c.setLineWidth(1.0)
    c.rect(margin, info_y, info_w, info_h, stroke=1, fill=0)
    c.rect(margin + info_w, info_y, info_w, info_h, stroke=1, fill=0)

    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(margin + 8, info_y + info_h - 17, "Executive Summary")
    y = info_y + info_h - 33
    for line in build_executive_summary_lines(summary, totals):
        y = _pdf_draw_wrapped_text(c, f"- {line}", margin + 12, y, info_w - 24, "Helvetica", 8.2, 10.5, REPORT_TEXT, max_lines=2)

    cov_x = margin + info_w
    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.setFont("Helvetica-Bold", 11)
    c.drawString(cov_x + 8, info_y + info_h - 17, "Data Availability / Coverage")
    y = info_y + info_h - 34
    c.setFont("Helvetica-Bold", 8.2)
    c.setFillColor(_pdf_hex(REPORT_TEXT))
    defined_count = len(defined_machines) if defined_machines else totals["machines_used"]
    c.drawString(cov_x + 8, y, f"Machines visible in Indusuite view: {totals['machines_used']} of {defined_count} defined welding machines.")
    y -= 12
    if missing_machines:
        c.setFont("Helvetica-Bold", 8.2)
        c.setFillColor(_pdf_hex(REPORT_ORANGE))
        c.drawString(cov_x + 8, y, "Machines not present in the dashboard feed for this date:")
        y -= 11
        for machine in missing_machines[:6]:
            y = _pdf_draw_wrapped_text(c, f"- {label_machine_with_code(machine)}", cov_x + 11, y, info_w - 22, "Helvetica-Bold", 7.7, 9.3, REPORT_TEXT, max_lines=1)
        if len(missing_machines) > 6:
            y = _pdf_draw_wrapped_text(c, f"- {len(missing_machines) - 6} more machines not shown here", cov_x + 11, y, info_w - 22, "Helvetica-Bold", 7.7, 9.3, REPORT_TEXT, max_lines=1)
        _pdf_draw_wrapped_text(c, "Reason: Indusuite has not provided data for these machines for this report period, so they are excluded from dashboard calculations.", cov_x + 8, y, info_w - 16, "Helvetica", 7.5, 9, REPORT_ORANGE, max_lines=2)
    else:
        _pdf_draw_wrapped_text(c, "All defined machines are present in the dashboard feed for this report period.", cov_x + 8, y, info_w - 16, "Helvetica", 8.2, 10, REPORT_TEXT, max_lines=3)

    # Charts area
    chart_y = 76
    chart_h = info_y - chart_y
    chart_w = info_w
    c.setStrokeColor(_pdf_hex(REPORT_BORDER))
    c.setLineWidth(0.8)
    c.rect(margin, chart_y, chart_w, chart_h, stroke=1, fill=0)
    c.rect(margin + chart_w, chart_y, chart_w, chart_h, stroke=1, fill=0)

    arc_png = make_report_arc_wire_chart_image(summary)
    amp_png = make_report_ampere_chart_image(summary)
    _pdf_draw_image(c, arc_png, margin + 12, chart_y + 18, chart_w - 24, chart_h - 34)
    _pdf_draw_image(c, amp_png, margin + chart_w + 12, chart_y + 18, chart_w - 24, chart_h - 34)

    _pdf_draw_footer(c, page_w, date_label)


def _pdf_draw_machine_card(c, x: float, y: float, w: float, h: float, machine_row: pd.Series, report_df: pd.DataFrame):
    c.setStrokeColor(_pdf_hex(REPORT_BLUE))
    c.setLineWidth(1.5)
    c.rect(x, y, w, h, stroke=1, fill=0)

    display_name = str(machine_row["Display Name"])
    code = str(machine_row["Machine Code"])
    machine_name = str(machine_row["Machine Name"])
    machine_df = report_df[report_df["Machine Name"].astype("string") == machine_name]

    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.setFont("Helvetica-Bold", 11)
    _pdf_draw_wrapped_text(c, display_name, x + 6, y + h - 15, w - 12, "Helvetica-Bold", 11, 12, REPORT_BLUE, max_lines=1)
    _pdf_draw_wrapped_text(c, code, x + 6, y + h - 29, w - 12, "Helvetica", 7.5, 9, REPORT_MUTED, max_lines=1)

    # Metric mini-table
    table_y = y + h - 70
    table_h = 39
    c.setFillColor(_pdf_hex(REPORT_LIGHT))
    c.setStrokeColor(_pdf_hex(REPORT_BORDER))
    c.setLineWidth(0.5)
    c.rect(x, table_y, w, table_h, stroke=1, fill=1)
    for i in range(1, 3):
        c.line(x + w * i / 3, table_y, x + w * i / 3, table_y + table_h)
    c.line(x, table_y + table_h / 2, x + w, table_y + table_h / 2)

    arc = safe_float(machine_row["Arc Time seconds"])
    wire = safe_float(machine_row["Wire Consumed kg"])
    idle = safe_float(machine_row["Idle Time seconds"])
    util = safe_float(machine_row["Utilization %"])
    ach = safe_float(machine_row["Achievement %"])
    amp = safe_float(machine_row["Avg Ampere"])
    amp_label = f"{amp:.1f}" + ("*" if bool(machine_row.get("Ampere Needs Validation", False)) else "")

    labels = [
        ("Arc Time", format_duration_from_seconds(arc)),
        ("Wire", f"{wire:.1f} kg"),
        ("Idle", format_duration_from_seconds(idle)),
        ("Util.", f"{util:.1f}%"),
        ("Ach.", f"{ach:.1f}%" if ach > 0 else "-"),
        ("Avg A", amp_label),
    ]
    for idx, (lab, val) in enumerate(labels):
        col = idx % 3
        row = 1 - idx // 3
        tx = x + col * w / 3 + 5
        ty = table_y + row * table_h / 2 + 5
        c.setFillColor(_pdf_hex(REPORT_TEXT))
        c.setFont("Helvetica-Bold", 7.6)
        c.drawString(tx, ty, f"{lab}: ")
        c.setFont("Helvetica", 7.6)
        c.drawString(tx + 39, ty, val)

    chart_png = make_report_hourly_chart_image(machine_df, display_name, code)
    _pdf_draw_image(c, chart_png, x + 30, y + 42, w - 60, h - 118)

    summary = machine_report_summary_sentence(machine_row, machine_df)
    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.setFont("Helvetica-Bold", 7.7)
    c.drawString(x + 6, y + 19, "Summary:")
    _pdf_draw_wrapped_text(c, summary, x + 52, y + 19, w - 58, "Helvetica", 7.5, 9, REPORT_TEXT, max_lines=2)


def _pdf_draw_missing_card(c, x: float, y: float, w: float, h: float, missing_machines: list[str], ampere_issues: list[str], date_label: str):
    c.setStrokeColor(_pdf_hex(REPORT_ORANGE))
    c.setLineWidth(1.8)
    c.rect(x, y, w, h, stroke=1, fill=0)
    c.setFillColor(_pdf_hex(REPORT_ORANGE))
    c.setFont("Helvetica-Bold", 14)
    c.drawString(x + 8, y + h - 24, "Machines Not Present in Indusuite Data")

    text_y = y + h - 56
    text_y = _pdf_draw_wrapped_text(
        c,
        f"Reason: Indusuite has not provided data for these machines for {date_label}; therefore they are not shown in the dashboard view or included in the calculated machine count.",
        x + 8,
        text_y,
        w - 16,
        "Helvetica",
        8.3,
        10.5,
        REPORT_TEXT,
        max_lines=4,
    )
    text_y -= 8
    for machine in missing_machines[:10]:
        text_y = _pdf_draw_wrapped_text(c, f"- {label_machine_with_code(machine)}", x + 8, text_y, w - 16, "Helvetica-Bold", 8.0, 10, REPORT_TEXT, max_lines=1)
    if len(missing_machines) > 10:
        text_y = _pdf_draw_wrapped_text(c, f"- {len(missing_machines) - 10} more machines", x + 8, text_y, w - 16, "Helvetica-Bold", 8.0, 10, REPORT_TEXT, max_lines=1)

    text_y -= 10
    c.setFillColor(_pdf_hex(REPORT_BLUE))
    c.setFont("Helvetica-Bold", 9)
    c.drawString(x + 8, text_y, "Recommended check:")
    text_y -= 16
    text_y = _pdf_draw_wrapped_text(c, "Confirm whether these machines were offline or whether data mapping/connectivity was missing in the Indusuite feed.", x + 8, text_y, w - 16, "Helvetica", 8.2, 10, REPORT_TEXT, max_lines=3)

    if ampere_issues:
        text_y -= 10
        c.setFillColor(_pdf_hex(REPORT_BLUE))
        c.setFont("Helvetica-Bold", 9)
        c.drawString(x + 8, text_y, "Data quality note:")
        text_y -= 16
        issue_text = ", ".join(ampere_issues)
        _pdf_draw_wrapped_text(c, f"{issue_text} show arc time but 0.0 A average ampere; verify ampere sensor/configuration.", x + 8, text_y, w - 16, "Helvetica", 8.2, 10, REPORT_TEXT, max_lines=4)


def _pdf_draw_machine_pages(c, report_df: pd.DataFrame, summary: pd.DataFrame, missing_machines: list[str], defined_machines: list[str], date_label: str):
    from reportlab.lib.pagesizes import A3, landscape

    page_w, page_h = landscape(A3)
    margin = 18
    header_y = page_h - 34
    grid_top = page_h - 58
    grid_bottom = 80
    card_w = (page_w - 2 * margin) / 2
    card_h = (grid_top - grid_bottom) / 2

    order_map = {machine: idx for idx, machine in enumerate(defined_machines)}
    ordered = summary.copy()
    ordered["Report Order"] = ordered["Machine Name"].astype(str).map(order_map).fillna(9999).astype(int)
    ordered = ordered.sort_values(["Report Order", "Display Name"])

    items = [("machine", row) for _, row in ordered.iterrows()]
    if missing_machines:
        items.append(("missing", None))

    ampere_issues = ordered.loc[ordered["Ampere Needs Validation"], "Display Name"].astype(str).tolist()

    for page_start in range(0, len(items), 4):
        c.showPage()
        c.setFillColor(_pdf_hex(REPORT_BLUE))
        c.setFont("Helvetica-Bold", 15)
        c.drawString(margin, header_y, "Machine-wise Hourly Productivity Graphs")
        c.setFillColor(_pdf_hex(REPORT_MUTED))
        c.setFont("Helvetica", 9)
        c.drawString(margin + 340, header_y, f"|  Date: {date_label}")

        c.setStrokeColor(_pdf_hex(REPORT_BLUE))
        c.setLineWidth(1.5)
        c.rect(margin, grid_bottom, page_w - 2 * margin, grid_top - grid_bottom, stroke=1, fill=0)
        c.line(margin + card_w, grid_bottom, margin + card_w, grid_top)
        c.line(margin, grid_bottom + card_h, page_w - margin, grid_bottom + card_h)

        page_items = items[page_start:page_start + 4]
        positions = [
            (margin, grid_bottom + card_h),
            (margin + card_w, grid_bottom + card_h),
            (margin, grid_bottom),
            (margin + card_w, grid_bottom),
        ]
        for idx, item in enumerate(page_items):
            item_type, item_data = item
            x, y = positions[idx]
            if item_type == "machine":
                _pdf_draw_machine_card(c, x, y, card_w, card_h, item_data, report_df)
            else:
                _pdf_draw_missing_card(c, x, y, card_w, card_h, missing_machines, ampere_issues, date_label)

        _pdf_draw_footer(c, page_w, date_label)


def generate_welding_summary_pdf(report_df: pd.DataFrame, defined_machines: list[str] | None = None) -> bytes:
    """
    Generate the downloadable PDF summary report in the same style as the sample.

    The report contains:
    - Page 1 executive KPI summary and two machine-wise charts.
    - Following pages with four machine-wise hourly productivity graph cards per page.
    - Optional missing-machine coverage card based on the defined machine list.
    """
    try:
        from reportlab.lib.pagesizes import A3, landscape
        from reportlab.pdfgen import canvas
    except Exception as exc:
        raise RuntimeError(
            "PDF report generation requires reportlab. Install it with: pip install reportlab"
        ) from exc

    report_df = report_df.copy()
    report_df["Date"] = pd.to_datetime(report_df["Date"], errors="coerce").dt.normalize()
    report_df["Machine Name"] = report_df["Machine Name"].astype("string")
    report_df = report_df.dropna(subset=["Date"])
    if report_df.empty:
        raise ValueError("No data is available for the PDF report.")

    defined_machines = defined_machines or []
    summary = build_report_machine_summary(report_df)
    totals = build_report_totals(report_df)
    missing_machines = build_missing_machines(report_df, defined_machines)
    date_label = report_date_label(report_df)

    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=landscape(A3))
    c.setTitle(f"Welding Productivity Report - {date_label}")
    c.setAuthor("Indusuite Welding Dashboard")

    _pdf_draw_page1(c, report_df, summary, totals, defined_machines, missing_machines, date_label)
    _pdf_draw_machine_pages(c, report_df, summary, missing_machines, defined_machines, date_label)

    c.save()
    buffer.seek(0)
    return buffer.getvalue()


# ------------------------------------------------------------
# Upload
# ------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload InduSuite Excel file",
    type=["xlsx", "xls", "csv", "parquet"],
)

if uploaded_file is None:
    st.info("Upload your raw InduSuite Excel file or refined hourly file to view the dashboard. Raw files are converted to accurate hourly machine data automatically.")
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
valid_ampere = pd.to_numeric(filtered["Avg Ampere"], errors="coerce")
valid_ampere = valid_ampere[valid_ampere > 0]
avg_ampere = float(valid_ampere.mean()) if not valid_ampere.empty else 0

k1, k2, k3, k4, k5, k6, k7 = st.columns(7)
k1.metric("Machines used", f"{filtered['Machine Name'].nunique()}")
k2.metric("Arc time", format_duration_from_seconds(total_arc_seconds))
k3.metric("Wire consumed", format_kg(total_wire))
k4.metric("Idle time", format_duration_from_seconds(total_idle_seconds))
k5.metric("Utilization", format_pct(avg_util))
k6.metric("Achievement", format_pct(avg_ach))
k7.metric("Avg Ampere", format_ampere(avg_ampere))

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
elif selected_kpi == "Avg Ampere":
    st.caption("Avg Ampere is averaged from positive ampere readings only, so idle/no-reading hours do not dilute the current KPI.")
elif view_type == "24-hour productivity":
    st.caption("Hours are shown as real 24-hour clock labels from 00 to 23. Seconds are removed from time labels for readability.")
else:
    st.caption("The chart shows the selected KPI for the chosen date range and selected machines.")


# ------------------------------------------------------------
# PDF summary report download
# ------------------------------------------------------------
with st.expander("Download PDF summary report", expanded=True):
    st.markdown(
        "Generate a professional PDF report in the same structure as the sample: executive summary, coverage, machine-wise charts, and hourly machine cards."
    )

    r1, r2 = st.columns([1.3, 1.0])
    with r1:
        report_scope = st.radio(
            "PDF report data",
            ["Selected date range - all machines", "Current filtered dashboard view"],
            horizontal=True,
        )
    with r2:
        include_defined_list = st.checkbox(
            "Use defined machine list for coverage section",
            value=True,
            help="Keep this enabled to show machines visible vs machines not present, like the uploaded sample PDF.",
        )

    defined_machines_text = ""
    if include_defined_list:
        defined_machines_text = st.text_area(
            "Defined welding machines, one per line",
            value=default_defined_machine_text(),
            height=145,
            help="Edit this list if your plant machine master has changed. You can enter either machine codes or expanded names with [code].",
        )

    if report_scope == "Selected date range - all machines":
        report_source_df = df.loc[date_mask].copy()
    else:
        report_source_df = filtered.copy()

    defined_machines = parse_defined_machines(defined_machines_text) if include_defined_list else []

    report_signature = (
        str(start_ts.date()),
        str(end_ts.date()),
        report_scope,
        tuple(sorted(report_source_df["Machine Name"].astype("string").unique())),
        int(len(report_source_df)),
        round(float(pd.to_numeric(report_source_df["Arc Time seconds"], errors="coerce").fillna(0).sum()), 3),
        round(float(pd.to_numeric(report_source_df["Wire Consumed kg"], errors="coerce").fillna(0).sum()), 3),
        tuple(defined_machines),
    )

    generate_col, status_col = st.columns([0.8, 1.2])
    with generate_col:
        generate_pdf_clicked = st.button("Generate PDF report", type="primary")

    if generate_pdf_clicked:
        try:
            with st.spinner("Generating PDF report with charts..."):
                pdf_bytes = generate_welding_summary_pdf(report_source_df, defined_machines)
            st.session_state["welding_pdf_report_bytes"] = pdf_bytes
            st.session_state["welding_pdf_report_signature"] = report_signature
            st.session_state["welding_pdf_report_name"] = f"Welding_Productivity_Report_{report_file_date_label(report_source_df)}.pdf"
            st.success("PDF report is ready for download.")
        except Exception as e:
            st.error("Could not generate the PDF report.")
            st.exception(e)

    stored_signature = st.session_state.get("welding_pdf_report_signature")
    stored_pdf = st.session_state.get("welding_pdf_report_bytes")
    stored_name = st.session_state.get("welding_pdf_report_name", "Welding_Productivity_Report.pdf")

    with status_col:
        if stored_pdf and stored_signature == report_signature:
            st.download_button(
                "Download PDF summary report",
                data=stored_pdf,
                file_name=stored_name,
                mime="application/pdf",
            )
        elif stored_pdf and stored_signature != report_signature:
            st.info("Filters or machine list changed. Click Generate PDF report again to refresh the download.")
        else:
            st.caption("Click Generate PDF report to build the downloadable report.")

    st.caption("For a daily plant report like the sample PDF, select one date and use 'Selected date range - all machines'.")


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
