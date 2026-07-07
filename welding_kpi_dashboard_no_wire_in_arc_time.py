import io
import re
from datetime import date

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
# Helpers
# ------------------------------------------------------------
NEUTRAL = "#4b5563"
LIGHT_NEUTRAL = "#b8bec8"
GRID = "#e5e7eb"

RAW_REQUIRED = ["Machine name", "Created", "Arc time (s)", "Avg A (A)", "Avg V (V)", "Wire consumed (kg)"]
FINAL_REQUIRED = [
    "Date", "Month", "Day", "Hour", "Hour Label", "Machine Name",
    "Arc Time seconds", "Arc Time minutes", "Arc Time hours", "Avg Ampere",
    "Avg Voltage", "Wire Consumed kg", "Idle Time seconds", "Idle Time minutes",
    "Idle Time hours", "Utilization %", "Planned Wire kg", "Achievement %"
]


def normalize_col_name(c: str) -> str:
    return re.sub(r"\s+", " ", str(c).strip())


def pick_sheet(uploaded_file):
    """Return a dataframe from the best sheet in an uploaded workbook."""
    xls = pd.ExcelFile(uploaded_file)
    # Prefer already refined hourly sheet if present
    for name in xls.sheet_names:
        if normalize_col_name(name).lower() in {"hourly_machine_data", "hourly machine data"}:
            return pd.read_excel(xls, sheet_name=name), name
    # Prefer first visible/first sheet otherwise
    return pd.read_excel(xls, sheet_name=xls.sheet_names[0]), xls.sheet_names[0]


def to_datetime_any(series: pd.Series) -> pd.Series:
    """Convert normal datetime strings or Excel serial datetime values."""
    # First try normal datetime parsing
    dt = pd.to_datetime(series, errors="coerce", dayfirst=False)

    # For values that failed, try Excel serial conversion
    numeric = pd.to_numeric(series, errors="coerce")
    serial_mask = dt.isna() & numeric.notna() & (numeric > 20000) & (numeric < 80000)
    if serial_mask.any():
        dt_serial = pd.to_datetime(numeric[serial_mask], unit="D", origin="1899-12-30", errors="coerce")
        dt.loc[serial_mask] = dt_serial

    return dt


def clean_numeric(series: pd.Series, keep_zero_valid: bool = True) -> pd.Series:
    cleaned = series.replace(["-", "", " ", "NaN", "nan", "NULL", "null"], np.nan)
    cleaned = pd.to_numeric(cleaned, errors="coerce")
    cleaned = cleaned.replace([-2147483648, -2147483647], np.nan)
    cleaned = cleaned.mask(cleaned < 0, 0)
    if keep_zero_valid:
        return cleaned.fillna(0)
    return cleaned


def transform_raw_to_hourly(df_raw: pd.DataFrame) -> pd.DataFrame:
    df = df_raw.copy()
    df.columns = [normalize_col_name(c) for c in df.columns]

    # Flexible column mapping
    col_map = {}
    lowered = {c.lower(): c for c in df.columns}
    candidates = {
        "Machine name": ["machine name", "machine", "equipment", "asset"],
        "Created": ["created", "created at", "date time", "datetime", "time"],
        "Arc time (s)": ["arc time (s)", "arc time", "ark time (s)", "ark time"],
        "Avg A (A)": ["avg a (a)", "avg a", "average ampere", "avg ampere", "ampere"],
        "Avg V (V)": ["avg v (v)", "avg v", "average voltage", "avg voltage", "voltage"],
        "Wire consumed (kg)": ["wire consumed (kg)", "wire consumed", "wire consumption", "wire kg"],
    }
    for std, opts in candidates.items():
        for opt in opts:
            if opt in lowered:
                col_map[std] = lowered[opt]
                break
    missing = [c for c in RAW_REQUIRED if c not in col_map]
    if missing:
        raise ValueError(f"Missing required raw columns: {missing}. Available columns: {list(df.columns)}")

    out = pd.DataFrame()
    out["Machine Name"] = df[col_map["Machine name"]].astype(str).str.strip().replace({"": "Unknown", "nan": "Unknown"})
    out["Created"] = to_datetime_any(df[col_map["Created"]])
    out["Arc Time seconds"] = clean_numeric(df[col_map["Arc time (s)"]], keep_zero_valid=True)
    out["Wire Consumed kg"] = clean_numeric(df[col_map["Wire consumed (kg)"]], keep_zero_valid=True)

    # For ampere/voltage averages, invalid and non-positive are ignored. If all invalid, final avg = 0.
    out["Avg Ampere valid"] = clean_numeric(df[col_map["Avg A (A)"]], keep_zero_valid=False)
    out["Avg Voltage valid"] = clean_numeric(df[col_map["Avg V (V)"]], keep_zero_valid=False)
    out.loc[out["Avg Ampere valid"] <= 0, "Avg Ampere valid"] = np.nan
    out.loc[out["Avg Voltage valid"] <= 0, "Avg Voltage valid"] = np.nan

    out = out.dropna(subset=["Created"])
    out["Date"] = out["Created"].dt.date
    out["Month"] = out["Created"].dt.strftime("%B")
    out["Day"] = out["Created"].dt.day
    out["Hour"] = out["Created"].dt.hour + 1  # dashboard hours 1-24

    grouped = (
        out.groupby(["Date", "Month", "Day", "Hour", "Machine Name"], as_index=False)
        .agg(
            **{
                "Arc Time seconds": ("Arc Time seconds", "sum"),
                "Avg Ampere": ("Avg Ampere valid", "mean"),
                "Avg Voltage": ("Avg Voltage valid", "mean"),
                "Wire Consumed kg": ("Wire Consumed kg", "sum"),
                "Raw Session Count": ("Machine Name", "size"),
            }
        )
    )

    # Build full 24-hour structure for every date and machine
    dates = sorted(out["Date"].dropna().unique())
    machines = sorted(out["Machine Name"].dropna().unique())
    base = pd.MultiIndex.from_product([dates, range(1, 25), machines], names=["Date", "Hour", "Machine Name"]).to_frame(index=False)
    base["Date"] = pd.to_datetime(base["Date"]).dt.date
    base["Month"] = pd.to_datetime(base["Date"]).dt.strftime("%B")
    base["Day"] = pd.to_datetime(base["Date"]).dt.day

    hourly = base.merge(grouped, on=["Date", "Month", "Day", "Hour", "Machine Name"], how="left")
    for c in ["Arc Time seconds", "Avg Ampere", "Avg Voltage", "Wire Consumed kg", "Raw Session Count"]:
        hourly[c] = pd.to_numeric(hourly[c], errors="coerce").fillna(0)

    hourly["Arc Time seconds"] = hourly["Arc Time seconds"].clip(lower=0)
    hourly["Arc Time minutes"] = hourly["Arc Time seconds"] / 60
    hourly["Arc Time hours"] = hourly["Arc Time seconds"] / 3600
    hourly["Idle Time seconds"] = (3600 - hourly["Arc Time seconds"]).clip(lower=0)
    hourly["Idle Time minutes"] = hourly["Idle Time seconds"] / 60
    hourly["Idle Time hours"] = hourly["Idle Time seconds"] / 3600
    hourly["Utilization %"] = (hourly["Arc Time seconds"] / 3600 * 100).clip(lower=0, upper=100)
    hourly["Planned Wire kg"] = 3.0
    hourly["Achievement %"] = np.where(hourly["Planned Wire kg"] > 0, hourly["Wire Consumed kg"] / hourly["Planned Wire kg"] * 100, 0)
    hourly["Hour Label"] = hourly["Hour"].astype(str)

    return hourly[FINAL_REQUIRED + ["Raw Session Count"]]


def standardize_refined(df_in: pd.DataFrame) -> pd.DataFrame:
    df = df_in.copy()
    df.columns = [normalize_col_name(c) for c in df.columns]

    # If refined sheet used 0-23, convert to 1-24 for display
    if "Hour" in df.columns:
        df["Hour"] = pd.to_numeric(df["Hour"], errors="coerce").fillna(0).astype(int)
        if df["Hour"].min() == 0:
            df["Hour"] = df["Hour"] + 1

    if "Machine" in df.columns and "Machine Name" not in df.columns:
        df["Machine Name"] = df["Machine"]

    # Convert Date safely
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.date
    df = df.dropna(subset=["Date"])
    df["Month"] = pd.to_datetime(df["Date"]).dt.strftime("%B")
    df["Day"] = pd.to_datetime(df["Date"]).dt.day
    df["Hour Label"] = df["Hour"].astype(int).astype(str)

    numeric_cols = [
        "Arc Time seconds", "Arc Time minutes", "Arc Time hours", "Avg Ampere", "Avg Voltage",
        "Wire Consumed kg", "Idle Time seconds", "Idle Time minutes", "Idle Time hours",
        "Utilization %", "Planned Wire kg", "Achievement %"
    ]
    for c in numeric_cols:
        if c not in df.columns:
            df[c] = 0
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).clip(lower=0)

    if "Planned Wire kg" in df.columns:
        # Enforce project rule: 3 kg per machine per hour
        df["Planned Wire kg"] = 3.0
    df["Achievement %"] = np.where(df["Planned Wire kg"] > 0, df["Wire Consumed kg"] / df["Planned Wire kg"] * 100, 0)

    return df[FINAL_REQUIRED]


def load_data(uploaded_file) -> pd.DataFrame:
    df_sheet, sheet_name = pick_sheet(uploaded_file)
    cols = [normalize_col_name(c) for c in df_sheet.columns]
    if set(["Date", "Hour", "Machine Name"]).issubset(set(cols)) or set(["Date", "Hour", "Machine"]).issubset(set(cols)):
        df = standardize_refined(df_sheet)
    else:
        df = transform_raw_to_hourly(df_sheet)
    return df


def format_hours(x):
    return f"{x:.1f} hr"


def format_kg(x):
    return f"{x:.1f} kg"


def format_pct(x):
    return f"{x:.1f}%"


def format_duration_from_seconds(seconds):
    """Return human-readable exact arc time like 9m 36s or 1h 09m 36s."""
    total_seconds = int(round(float(seconds or 0)))
    if total_seconds <= 0:
        return "0s"
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    if minutes > 0:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def duration_text_list(seconds_series):
    return [format_duration_from_seconds(v) for v in seconds_series]

def kg_text_list(value_series):
    return [f"{float(v or 0):.2f} kg" for v in value_series]


def apply_big_kg_text(fig, font_size=18):
    """Make Planned/Actual wire kg labels larger and easier to read."""
    fig.update_traces(
        textfont=dict(size=font_size, color="#111827"),
        cliponaxis=False,
        selector=dict(type="bar"),
    )
    fig.update_layout(
        uniformtext_minsize=font_size,
        uniformtext_mode="show",
    )
    return fig


def pct_text_list(value_series):
    return [f"{float(v or 0):.1f}%" for v in value_series]


def apply_kg_hover_and_labels(fig, value_series, label_name="Wire consumed"):
    """Show kg values on bar charts and hover."""
    labels = kg_text_list(value_series)
    fig.update_traces(
        customdata=labels,
        text=[label if label != "0.00 kg" else "" for label in labels],
        textposition="outside",
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
        selector=dict(type="bar"),
    )
    return fig


def apply_duration_hover_and_labels(fig, seconds_series, label_name="Time"):
    """Show exact duration like 9m 36s on bar charts and hover."""
    labels = duration_text_list(seconds_series)
    fig.update_traces(
        customdata=labels,
        text=[label if label != "0s" else "" for label in labels],
        textposition="outside",
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
        selector=dict(type="bar"),
    )
    return fig


def add_scatter_percent_labels(fig, x_values, y_values, label_name="Percentage"):
    labels = pct_text_list(y_values)
    fig.update_traces(
        mode="lines+markers+text",
        text=[label if label != "0.0%" else "" for label in labels],
        textposition="top center",
        customdata=labels,
        hovertemplate=f"%{{x}}<br>{label_name}: %{{customdata}}<extra></extra>",
    )
    return fig


def apply_arc_time_hover_and_labels(fig, seconds_series, wire_series=None):
    """Show only exact arc time in labels/hover for Total Arc Time charts."""
    time_labels = duration_text_list(seconds_series)

    fig.update_traces(
        customdata=time_labels,
        text=[time if time != "0s" else "" for time in time_labels],
        textposition="outside",
        hovertemplate="%{x}<br>Arc time: %{customdata}<extra></extra>",
        selector=dict(type="bar"),
    )
    return fig


def make_daily_arc_time_labels_visible(fig):
    """For daily arc time chart: rotate labels so long time values are readable."""
    fig.update_traces(
        textangle=-75,              # change to -90 for fully vertical or -45 for less tilt
        textfont=dict(size=12, color="#111827"),
        cliponaxis=False,
        selector=dict(type="bar"),
    )
    fig.update_layout(
        margin=dict(l=20, r=20, t=105, b=70),
        uniformtext_minsize=11,
        uniformtext_mode="show",
    )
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
    """Force X-axis to display all hours 1 to 24, even when some hours have zero/empty data."""
    fig.update_xaxes(
        tickmode="array",
        tickvals=list(range(1, 25)),
        ticktext=[str(i) for i in range(1, 25)],
        range=[0.5, 24.5],
        title_text="Hour"
    )
    return fig


def make_daily_chart(daily, kpi):
    if kpi == "Total Arc Time":
        fig = go.Figure(go.Bar(x=daily["DateLabel"], y=daily["Arc Time minutes"], marker_color=NEUTRAL, name="Arc time"))
        fig = apply_arc_time_hover_and_labels(fig, daily["Arc Time seconds"])
        fig = apply_neutral_layout(fig, "Daily productivity - Arc time", "Arc Time (minutes)")
        fig = make_daily_arc_time_labels_visible(fig)
        return fig

    if kpi == "Wire Consumed":
        fig = go.Figure(go.Bar(x=daily["DateLabel"], y=daily["Wire Consumed kg"], marker_color=NEUTRAL, name="Wire consumed"))
        fig = apply_kg_hover_and_labels(fig, daily["Wire Consumed kg"], "Wire consumed")
        return apply_neutral_layout(fig, "Daily productivity - Wire consumed", "Wire Consumed (kg)")

    if kpi == "Idle Time":
        fig = go.Figure(go.Bar(x=daily["DateLabel"], y=daily["Idle Time minutes"], marker_color=NEUTRAL, name="Idle time"))
        fig = apply_duration_hover_and_labels(fig, daily["Idle Time seconds"], "Idle time")
        return apply_neutral_layout(fig, "Daily productivity - Idle time", "Idle Time (minutes)")

    if kpi == "Avg Utilization":
        fig = go.Figure(go.Scatter(x=daily["DateLabel"], y=daily["Utilization %"], mode="lines+markers", line=dict(color=NEUTRAL), name="Utilization"))
        fig = add_scatter_percent_labels(fig, daily["DateLabel"], daily["Utilization %"], "Utilization")
        return apply_neutral_layout(fig, "Daily productivity - Avg utilization", "Utilization (%)")

    if kpi == "Avg Achievement":
        fig = go.Figure(go.Scatter(x=daily["DateLabel"], y=daily["Achievement %"], mode="lines+markers", line=dict(color=NEUTRAL), name="Achievement"))
        fig = add_scatter_percent_labels(fig, daily["DateLabel"], daily["Achievement %"], "Achievement")
        return apply_neutral_layout(fig, "Daily productivity - Avg achievement", "Achievement (%)")

    # Planned vs Actual Wire
    fig = go.Figure()
    fig.add_trace(go.Bar(x=daily["DateLabel"], y=daily["Planned Wire kg"], marker_color=LIGHT_NEUTRAL, name="Planned wire", text=kg_text_list(daily["Planned Wire kg"]), textposition="outside", hovertemplate="%{x}<br>Planned wire: %{text}<extra></extra>"))
    fig.add_trace(go.Bar(x=daily["DateLabel"], y=daily["Wire Consumed kg"], marker_color=NEUTRAL, name="Actual wire", text=kg_text_list(daily["Wire Consumed kg"]), textposition="outside", hovertemplate="%{x}<br>Actual wire: %{text}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig = apply_big_kg_text(fig, font_size=18)
    return apply_neutral_layout(fig, "Daily productivity - Planned vs actual wire", "Wire (kg)")

def make_machine_chart(machine, kpi):
    machine = machine.sort_values("Arc Time minutes", ascending=True)

    if kpi == "Total Arc Time":
        time_labels = duration_text_list(machine["Arc Time seconds"])
        fig = go.Figure(go.Bar(
            x=machine["Arc Time minutes"],
            y=machine["Machine Name"],
            orientation="h",
            marker_color=NEUTRAL,
            name="Arc time",
            customdata=time_labels,
            text=[time if time != "0s" else "" for time in time_labels],
            textposition="outside",
            hovertemplate="Machine: %{y}<br>Arc time: %{customdata}<extra></extra>",
        ))
        fig = apply_neutral_layout(fig, "Machine-wise arc time", "")
        fig.update_xaxes(title_text="Arc Time (minutes)")
        return fig

    if kpi == "Wire Consumed":
        machine = machine.sort_values("Wire Consumed kg", ascending=True)
        labels = kg_text_list(machine["Wire Consumed kg"])
        fig = go.Figure(go.Bar(x=machine["Wire Consumed kg"], y=machine["Machine Name"], orientation="h", marker_color=NEUTRAL, name="Wire consumed", text=labels, textposition="outside", hovertemplate="Machine: %{y}<br>Wire consumed: %{text}<extra></extra>"))
        fig = apply_neutral_layout(fig, "Machine-wise wire consumed", "")
        fig.update_xaxes(title_text="Wire Consumed (kg)")
        return fig

    if kpi == "Idle Time":
        machine = machine.sort_values("Idle Time minutes", ascending=True)
        labels = duration_text_list(machine["Idle Time seconds"])
        fig = go.Figure(go.Bar(x=machine["Idle Time minutes"], y=machine["Machine Name"], orientation="h", marker_color=NEUTRAL, name="Idle time", text=[label if label != "0s" else "" for label in labels], textposition="outside", customdata=labels, hovertemplate="Machine: %{y}<br>Idle time: %{customdata}<extra></extra>"))
        fig = apply_neutral_layout(fig, "Machine-wise idle time", "")
        fig.update_xaxes(title_text="Idle Time (minutes)")
        return fig

    if kpi == "Avg Utilization":
        machine = machine.sort_values("Utilization %", ascending=True)
        labels = pct_text_list(machine["Utilization %"])
        fig = go.Figure(go.Bar(x=machine["Utilization %"], y=machine["Machine Name"], orientation="h", marker_color=NEUTRAL, name="Utilization", text=labels, textposition="outside", hovertemplate="Machine: %{y}<br>Utilization: %{text}<extra></extra>"))
        fig = apply_neutral_layout(fig, "Machine-wise avg utilization", "")
        fig.update_xaxes(title_text="Utilization (%)")
        return fig

    if kpi == "Avg Achievement":
        machine = machine.sort_values("Achievement %", ascending=True)
        labels = pct_text_list(machine["Achievement %"])
        fig = go.Figure(go.Bar(x=machine["Achievement %"], y=machine["Machine Name"], orientation="h", marker_color=NEUTRAL, name="Achievement", text=labels, textposition="outside", hovertemplate="Machine: %{y}<br>Achievement: %{text}<extra></extra>"))
        fig = apply_neutral_layout(fig, "Machine-wise avg achievement", "")
        fig.update_xaxes(title_text="Achievement (%)")
        return fig

    machine = machine.sort_values("Wire Consumed kg", ascending=True)
    fig = go.Figure()
    fig.add_trace(go.Bar(x=machine["Planned Wire kg"], y=machine["Machine Name"], orientation="h", marker_color=LIGHT_NEUTRAL, name="Planned wire", text=kg_text_list(machine["Planned Wire kg"]), textposition="outside", hovertemplate="Machine: %{y}<br>Planned wire: %{text}<extra></extra>"))
    fig.add_trace(go.Bar(x=machine["Wire Consumed kg"], y=machine["Machine Name"], orientation="h", marker_color=NEUTRAL, name="Actual wire", text=kg_text_list(machine["Wire Consumed kg"]), textposition="outside", hovertemplate="Machine: %{y}<br>Actual wire: %{text}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig = apply_big_kg_text(fig, font_size=18)
    fig = apply_neutral_layout(fig, "Machine-wise planned vs actual wire", "")
    fig.update_xaxes(title_text="Wire (kg)")
    return fig

def make_hourly_chart(hourly, kpi):
    # Keep all 24 hours in the chart even when some hours have 0/empty data
    hourly = pd.DataFrame({"Hour": list(range(1, 25))}).merge(hourly, on="Hour", how="left").fillna(0)

    if kpi == "Total Arc Time":
        fig = go.Figure(go.Bar(x=hourly["Hour"], y=hourly["Arc Time minutes"], marker_color=NEUTRAL, name="Arc time"))
        fig = apply_arc_time_hover_and_labels(fig, hourly["Arc Time seconds"])
        fig = apply_neutral_layout(fig, "24-hour productivity - Arc time", "Arc Time (minutes)")
        return force_24_hour_xaxis(fig)

    if kpi == "Wire Consumed":
        fig = go.Figure(go.Bar(x=hourly["Hour"], y=hourly["Wire Consumed kg"], marker_color=NEUTRAL, name="Wire consumed"))
        fig = apply_kg_hover_and_labels(fig, hourly["Wire Consumed kg"], "Wire consumed")
        fig = apply_neutral_layout(fig, "24-hour productivity - Wire consumed", "Wire Consumed (kg)")
        return force_24_hour_xaxis(fig)

    if kpi == "Idle Time":
        fig = go.Figure(go.Bar(x=hourly["Hour"], y=hourly["Idle Time minutes"], marker_color=NEUTRAL, name="Idle time"))
        fig = apply_duration_hover_and_labels(fig, hourly["Idle Time seconds"], "Idle time")
        fig = apply_neutral_layout(fig, "24-hour productivity - Idle time", "Idle Time (minutes)")
        return force_24_hour_xaxis(fig)

    if kpi == "Avg Utilization":
        fig = go.Figure(go.Scatter(x=hourly["Hour"], y=hourly["Utilization %"], mode="lines+markers", line=dict(color=NEUTRAL), name="Utilization"))
        fig = add_scatter_percent_labels(fig, hourly["Hour"], hourly["Utilization %"], "Utilization")
        fig = apply_neutral_layout(fig, "24-hour productivity - Avg utilization", "Utilization (%)")
        return force_24_hour_xaxis(fig)

    if kpi == "Avg Achievement":
        fig = go.Figure(go.Scatter(x=hourly["Hour"], y=hourly["Achievement %"], mode="lines+markers", line=dict(color=NEUTRAL), name="Achievement"))
        fig = add_scatter_percent_labels(fig, hourly["Hour"], hourly["Achievement %"], "Achievement")
        fig = apply_neutral_layout(fig, "24-hour productivity - Avg achievement", "Achievement (%)")
        return force_24_hour_xaxis(fig)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=hourly["Hour"], y=hourly["Planned Wire kg"], marker_color=LIGHT_NEUTRAL, name="Planned wire", text=kg_text_list(hourly["Planned Wire kg"]), textposition="outside", hovertemplate="Hour %{x}<br>Planned wire: %{text}<extra></extra>"))
    fig.add_trace(go.Bar(x=hourly["Hour"], y=hourly["Wire Consumed kg"], marker_color=NEUTRAL, name="Actual wire", text=kg_text_list(hourly["Wire Consumed kg"]), textposition="outside", hovertemplate="Hour %{x}<br>Actual wire: %{text}<extra></extra>"))
    fig.update_layout(barmode="group")
    fig = apply_big_kg_text(fig, font_size=18)
    fig = apply_neutral_layout(fig, "24-hour productivity - Planned vs actual wire", "Wire (kg)")
    return force_24_hour_xaxis(fig)

def aggregate_for_util(df, group_cols):
    """Aggregate while calculating utilization/achievement from sums."""
    grouped = df.groupby(group_cols, as_index=False).agg(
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
        }
    )
    available_hours = df.groupby(group_cols).size().values  # one row = one machine-hour
    grouped["Available Hours"] = available_hours
    grouped["Utilization %"] = np.where(grouped["Available Hours"] > 0, grouped["Arc Time hours"] / grouped["Available Hours"] * 100, 0).clip(0, 100)
    grouped["Achievement %"] = np.where(grouped["Planned Wire kg"] > 0, grouped["Wire Consumed kg"] / grouped["Planned Wire kg"] * 100, 0)
    return grouped

# ------------------------------------------------------------
# Upload
# ------------------------------------------------------------
uploaded_file = st.file_uploader("Upload InduSuite Excel file", type=["xlsx", "xls"])

if uploaded_file is None:
    st.info("Upload your raw InduSuite Excel file or refined hourly Excel file to view the dashboard.")
    st.stop()

try:
    df = load_data(uploaded_file)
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
df["Date"] = pd.to_datetime(df["Date"]).dt.date
all_dates = sorted(df["Date"].unique())
all_machines = sorted(df["Machine Name"].unique())

f1, f2, f3, f4 = st.columns([1.6, 1.8, 2.2, 1.8])
with f1:
    view_type = st.selectbox("Chart view", ["Daily productivity", "24-hour productivity", "Machine-wise productivity"])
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
    selected_kpi = st.selectbox(
        "Select KPI",
        ["Total Arc Time", "Wire Consumed", "Idle Time", "Avg Utilization", "Avg Achievement", "Planned vs Actual Wire"],
    )

if not selected_machines:
    st.warning("Please select at least one machine.")
    st.stop()

if isinstance(selected_range, tuple):
    start_date, end_date = selected_range
else:
    start_date = end_date = selected_range

filtered = df[
    (df["Date"] >= start_date) &
    (df["Date"] <= end_date) &
    (df["Machine Name"].isin(selected_machines))
].copy()

if filtered.empty:
    st.warning("No data found for selected filters.")
    st.stop()

# ------------------------------------------------------------
# KPI cards
# ------------------------------------------------------------
total_arc = filtered["Arc Time hours"].sum()
total_arc_seconds = filtered["Arc Time seconds"].sum()
total_wire = filtered["Wire Consumed kg"].sum()
total_idle = filtered["Idle Time hours"].sum()
total_idle_seconds = filtered["Idle Time seconds"].sum()
total_plan = filtered["Planned Wire kg"].sum()  # 3 kg × machine-hours
available_hours = len(filtered)
avg_util = (total_arc / available_hours * 100) if available_hours else 0
avg_ach = (total_wire / total_plan * 100) if total_plan else 0

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Machines used", f"{filtered['Machine Name'].nunique()}")
k2.metric("Arc time", format_duration_from_seconds(total_arc_seconds))
k3.metric("Wire consumed", format_kg(total_wire))
k4.metric("Idle time", format_duration_from_seconds(total_idle_seconds))
k5.metric("Utilization", format_pct(avg_util))
k6.metric("Achievement", format_pct(avg_ach))

machines_used_text = ", ".join(sorted(filtered["Machine Name"].unique()))
st.markdown(f"<div class='small-note'><b>Machines in current view:</b> {machines_used_text}</div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# Build one chart only
# ------------------------------------------------------------
if view_type == "Daily productivity":
    daily = aggregate_for_util(filtered, ["Date"])
    daily["DateLabel"] = pd.to_datetime(daily["Date"]).dt.strftime("%d %b")
    fig = make_daily_chart(daily, selected_kpi)
elif view_type == "24-hour productivity":
    hourly = aggregate_for_util(filtered, ["Hour"])
    all_hours = pd.DataFrame({"Hour": list(range(1, 25))})
    hourly = all_hours.merge(hourly, on="Hour", how="left").fillna(0)
    fig = make_hourly_chart(hourly, selected_kpi)
else:
    machine = aggregate_for_util(filtered, ["Machine Name"])
    fig = make_machine_chart(machine, selected_kpi)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# Compact interpretation note
if selected_kpi == "Planned vs Actual Wire":
    st.caption("Planned wire is calculated as 3 kg per machine per hour. Actual wire is from InduSuite data.")
elif view_type == "24-hour productivity":
    st.caption("Hours are shown as 1 to 24. For Arc Time, Y-axis is in minutes and each bar shows exact arc time only.")
else:
    st.caption("The chart shows the selected KPI for the chosen date range and selected machines.")

# Optional download, compact and not visually heavy
with st.expander("Download filtered data"):
    csv = filtered.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV", data=csv, file_name="filtered_welding_dashboard_data.csv", mime="text/csv")
