import re
from typing import Optional, List

import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Welding Manager Dashboard", page_icon="⚙️", layout="wide")

# -----------------------------
# Helper functions
# -----------------------------

def clean_column_name(col: str) -> str:
    return str(col).strip().replace("\n", " ").replace("  ", " ")


def find_col(columns: List[str], keywords: List[str]) -> Optional[str]:
    """Find best matching column using keyword groups."""
    cols = list(columns)
    lower_map = {c: re.sub(r"[^a-z0-9]+", "", c.lower()) for c in cols}
    keys = [re.sub(r"[^a-z0-9]+", "", k.lower()) for k in keywords]
    for c, norm in lower_map.items():
        if all(k in norm for k in keys):
            return c
    return None


def load_excel_file(uploaded_file):
    xl = pd.ExcelFile(uploaded_file)
    sheet_names = xl.sheet_names

    # Prefer hourly sheet if available, otherwise daily summary, otherwise first sheet
    preferred = None
    for s in sheet_names:
        sl = s.lower()
        if "hour" in sl:
            preferred = s
            break
    if preferred is None:
        for s in sheet_names:
            sl = s.lower()
            if "daily" in sl or "summary" in sl:
                preferred = s
                break
    if preferred is None:
        preferred = sheet_names[0]

    df = pd.read_excel(uploaded_file, sheet_name=preferred)
    df.columns = [clean_column_name(c) for c in df.columns]
    return df, preferred, sheet_names


def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Standard column detection
    date_col = find_col(df.columns, ["date"])
    machine_col = find_col(df.columns, ["machine"])
    hour_col = find_col(df.columns, ["hour"])
    arc_hr_col = find_col(df.columns, ["arc", "hr"]) or find_col(df.columns, ["ark", "hr"])
    arc_min_col = find_col(df.columns, ["arc", "min"]) or find_col(df.columns, ["ark", "min"])
    arc_sec_col = find_col(df.columns, ["arc", "s"]) or find_col(df.columns, ["ark", "s"])
    wire_col = find_col(df.columns, ["actual", "wire"]) or find_col(df.columns, ["wire", "consumed"])
    idle_col = find_col(df.columns, ["idle", "hr"])
    util_col = find_col(df.columns, ["utilization"])
    amp_col = find_col(df.columns, ["ampere"]) or find_col(df.columns, ["amp"])
    volt_col = find_col(df.columns, ["voltage"]) or find_col(df.columns, ["volt"])
    plan_col = find_col(df.columns, ["planned", "wire"]) or find_col(df.columns, ["plan", "wire"])
    ach_col = find_col(df.columns, ["achievement"])

    if machine_col is None:
        st.error("Machine column was not found. Please check the uploaded file column names.")
        st.stop()

    # Rename columns into dashboard-friendly standard names
    rename = {machine_col: "Machine"}
    if date_col: rename[date_col] = "Date"
    if hour_col: rename[hour_col] = "Hour"
    if arc_hr_col: rename[arc_hr_col] = "Arc Time (hr)"
    if arc_min_col: rename[arc_min_col] = "Arc Time (min)"
    if arc_sec_col: rename[arc_sec_col] = "Arc Time (s)"
    if wire_col: rename[wire_col] = "Wire Consumed (kg)"
    if idle_col: rename[idle_col] = "Idle Time (hr)"
    if util_col: rename[util_col] = "Utilization %"
    if amp_col: rename[amp_col] = "Avg Ampere (A)"
    if volt_col: rename[volt_col] = "Avg Voltage (V)"
    if plan_col: rename[plan_col] = "Planned Wire (kg)"
    if ach_col: rename[ach_col] = "Achievement %"
    df = df.rename(columns=rename)

    # Clean numeric fields: empty / negative -> 0
    for col in df.columns:
        if col not in ["Date", "Machine"]:
            if col == "Hour":
                df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
            elif df[col].dtype == "object" or pd.api.types.is_numeric_dtype(df[col]):
                converted = pd.to_numeric(df[col], errors="coerce")
                # If mostly numeric, use converted. Otherwise keep as is.
                if converted.notna().sum() >= max(1, int(len(df) * 0.4)):
                    df[col] = converted.fillna(0).clip(lower=0)

    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    # Build missing time measures when possible
    if "Arc Time (hr)" not in df.columns:
        if "Arc Time (min)" in df.columns:
            df["Arc Time (hr)"] = df["Arc Time (min)"] / 60
        elif "Arc Time (s)" in df.columns:
            df["Arc Time (hr)"] = df["Arc Time (s)"] / 3600
        else:
            df["Arc Time (hr)"] = 0

    if "Wire Consumed (kg)" not in df.columns:
        df["Wire Consumed (kg)"] = 0

    if "Idle Time (hr)" not in df.columns:
        if "Hour" in df.columns:
            df["Idle Time (hr)"] = (1 - df["Arc Time (hr)"]).clip(lower=0)
        else:
            # Daily summary assumption: 24 hours per machine per date
            df["Idle Time (hr)"] = (24 - df["Arc Time (hr)"]).clip(lower=0)

    if "Utilization %" not in df.columns:
        base_hours = 1 if "Hour" in df.columns else 24
        df["Utilization %"] = (df["Arc Time (hr)"] / base_hours).clip(lower=0, upper=1)

    if "Planned Wire (kg)" not in df.columns:
        # User's plan: 3 kg per hour. For daily records use 24 hours x 3 kg.
        df["Planned Wire (kg)"] = 3 if "Hour" in df.columns else 72

    if "Achievement %" not in df.columns:
        df["Achievement %"] = df["Wire Consumed (kg)"] / df["Planned Wire (kg)"].replace(0, pd.NA)
        df["Achievement %"] = pd.to_numeric(df["Achievement %"], errors="coerce").fillna(0)

    if "Avg Ampere (A)" not in df.columns:
        df["Avg Ampere (A)"] = 0
    if "Avg Voltage (V)" not in df.columns:
        df["Avg Voltage (V)"] = 0

    # Ensure final numeric values are clean
    for col in ["Arc Time (hr)", "Wire Consumed (kg)", "Idle Time (hr)", "Utilization %", "Planned Wire (kg)", "Achievement %", "Avg Ampere (A)", "Avg Voltage (V)"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    return df


def format_pct(v):
    return f"{v * 100:.1f}%"


# -----------------------------
# UI
# -----------------------------

st.title("Welding Performance Dashboard")
st.caption("Simple manager-friendly view for arc time, wire consumption, idle time, utilization, ampere and voltage.")

uploaded_file = st.file_uploader("Upload welding Excel file", type=["xlsx", "xls"])

if uploaded_file is None:
    st.info("Upload your welding Excel file to generate the dashboard.")
    st.stop()

raw_df, selected_sheet, all_sheets = load_excel_file(uploaded_file)
df = prepare_data(raw_df)

has_hourly = "Hour" in df.columns

with st.expander("File information", expanded=False):
    st.write(f"Selected sheet: **{selected_sheet}**")
    st.write("Available sheets:", all_sheets)
    st.write("Detected columns:", list(df.columns))

if not has_hourly:
    st.warning(
        "This uploaded file does not contain an Hour column. So this dashboard is showing date-wise / daily machine performance. "
        "For true 0-23 hour-wise charts, upload the sheet/file that has Date + Hour + Machine data."
    )

# Sidebar filters
st.sidebar.header("Filters")
if "Date" in df.columns and df["Date"].notna().any():
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    date_range = st.sidebar.date_input("Select date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        df = df[(df["Date"] >= start_date) & (df["Date"] <= end_date)]

machines = sorted(df["Machine"].dropna().astype(str).unique())
selected_machines = st.sidebar.multiselect("Select machines", machines, default=machines)
df = df[df["Machine"].astype(str).isin(selected_machines)]

if has_hourly:
    min_hour = int(df["Hour"].min()) if len(df) else 0
    max_hour = int(df["Hour"].max()) if len(df) else 23
    hr_range = st.sidebar.slider("Hour range", 0, 23, (min_hour, max_hour))
    df = df[(df["Hour"] >= hr_range[0]) & (df["Hour"] <= hr_range[1])]

if df.empty:
    st.error("No data available after applying filters.")
    st.stop()

# KPIs
kpi_arc = df["Arc Time (hr)"].sum()
kpi_wire = df["Wire Consumed (kg)"].sum()
kpi_idle = df["Idle Time (hr)"].sum()
kpi_util = df["Utilization %"].mean()
kpi_ach = df["Achievement %"].mean()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total arc time", f"{kpi_arc:,.1f} hr")
c2.metric("Wire consumed", f"{kpi_wire:,.1f} kg")
c3.metric("Idle time", f"{kpi_idle:,.1f} hr")
c4.metric("Avg utilization", format_pct(kpi_util))
c5.metric("Avg achievement", format_pct(kpi_ach))

# Aggregations
machine_summary = df.groupby("Machine", as_index=False).agg({
    "Arc Time (hr)": "sum",
    "Wire Consumed (kg)": "sum",
    "Idle Time (hr)": "sum",
    "Planned Wire (kg)": "sum",
    "Achievement %": "mean",
    "Utilization %": "mean",
    "Avg Ampere (A)": "mean",
    "Avg Voltage (V)": "mean",
})

machine_summary = machine_summary.sort_values("Arc Time (hr)", ascending=False)

# -----------------------------
# Simple dashboard tabs
# -----------------------------

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Machine comparison", "Idle analysis", "Data table"])

with tab1:
    st.subheader("Manager overview")
    col1, col2 = st.columns(2)

    with col1:
        top_arc = machine_summary.sort_values("Arc Time (hr)", ascending=True)
        fig = px.bar(
            top_arc,
            x="Arc Time (hr)",
            y="Machine",
            orientation="h",
            title="Machine-wise arc time",
            text="Arc Time (hr)",
        )
        fig.update_traces(texttemplate="%{text:.1f} hr", textposition="outside")
        fig.update_layout(height=480, xaxis_title="Arc time (hours)", yaxis_title="Machine", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        wire = machine_summary.sort_values("Wire Consumed (kg)", ascending=True)
        fig = px.bar(
            wire,
            x="Wire Consumed (kg)",
            y="Machine",
            orientation="h",
            title="Machine-wise wire consumption",
            text="Wire Consumed (kg)",
        )
        fig.update_traces(texttemplate="%{text:.1f} kg", textposition="outside")
        fig.update_layout(height=480, xaxis_title="Wire consumed (kg)", yaxis_title="Machine", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    if "Date" in df.columns and df["Date"].notna().any():
        trend = df.groupby("Date", as_index=False).agg({
            "Arc Time (hr)": "sum",
            "Wire Consumed (kg)": "sum",
            "Idle Time (hr)": "sum",
        })
        col3, col4 = st.columns(2)
        with col3:
            fig = px.line(trend, x="Date", y="Arc Time (hr)", markers=True, title="Date-wise arc time trend")
            fig.update_layout(yaxis_title="Arc time (hours)", xaxis_title="Date")
            st.plotly_chart(fig, use_container_width=True)
        with col4:
            fig = px.line(trend, x="Date", y="Wire Consumed (kg)", markers=True, title="Date-wise wire consumption trend")
            fig.update_layout(yaxis_title="Wire consumed (kg)", xaxis_title="Date")
            st.plotly_chart(fig, use_container_width=True)

    if has_hourly:
        st.subheader("Hourly trend")
        hourly = df.groupby("Hour", as_index=False).agg({"Arc Time (hr)": "sum", "Wire Consumed (kg)": "sum"})
        fig = px.line(hourly, x="Hour", y="Arc Time (hr)", markers=True, title="Hour-wise total arc time")
        fig.update_layout(xaxis_title="Hour of day", yaxis_title="Arc time (hours)", xaxis=dict(dtick=1))
        st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.subheader("Machine comparison")

    compare = machine_summary.copy()
    compare["Utilization %"] = compare["Utilization %"] * 100
    compare["Achievement %"] = compare["Achievement %"] * 100

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(compare.sort_values("Utilization %", ascending=True), x="Utilization %", y="Machine", orientation="h", title="Average utilization by machine", text="Utilization %")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=480, xaxis_title="Utilization (%)", yaxis_title="Machine", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(compare.sort_values("Achievement %", ascending=True), x="Achievement %", y="Machine", orientation="h", title="Wire achievement by machine", text="Achievement %")
        fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig.update_layout(height=480, xaxis_title="Achievement (%)", yaxis_title="Machine", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    # Actual vs planned wire simple grouped bar chart
    plan_actual = compare[["Machine", "Planned Wire (kg)", "Wire Consumed (kg)"]].melt(id_vars="Machine", var_name="Type", value_name="Wire (kg)")
    fig = px.bar(plan_actual, x="Machine", y="Wire (kg)", color="Type", barmode="group", title="Planned vs actual wire consumption")
    fig.update_layout(xaxis_title="Machine", yaxis_title="Wire (kg)", xaxis_tickangle=-35)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Idle analysis")
    idle = machine_summary.sort_values("Idle Time (hr)", ascending=True)
    fig = px.bar(idle, x="Idle Time (hr)", y="Machine", orientation="h", title="Machine-wise idle time", text="Idle Time (hr)")
    fig.update_traces(texttemplate="%{text:.1f} hr", textposition="outside")
    fig.update_layout(height=520, xaxis_title="Idle time (hours)", yaxis_title="Machine", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Machines needing attention")
    attention = machine_summary.copy()
    attention["Utilization %"] = attention["Utilization %"] * 100
    attention["Achievement %"] = attention["Achievement %"] * 100
    attention["Status"] = "OK"
    attention.loc[attention["Utilization %"] < 5, "Status"] = "Very low utilization"
    attention.loc[(attention["Utilization %"] >= 5) & (attention["Utilization %"] < 15), "Status"] = "Low utilization"
    attention.loc[attention["Wire Consumed (kg)"] == 0, "Status"] = "No wire consumption"
    attention = attention.sort_values(["Utilization %", "Wire Consumed (kg)"])
    st.dataframe(attention[["Machine", "Arc Time (hr)", "Wire Consumed (kg)", "Idle Time (hr)", "Utilization %", "Achievement %", "Status"]], use_container_width=True)

with tab4:
    st.subheader("Cleaned filtered data")
    display_df = df.copy()
    if "Date" in display_df.columns:
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
    st.dataframe(display_df, use_container_width=True)

    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download filtered data as CSV", data=csv, file_name="welding_filtered_data.csv", mime="text/csv")
