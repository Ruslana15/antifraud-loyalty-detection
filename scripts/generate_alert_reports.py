from __future__ import annotations

import gc
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostClassifier
from openpyxl import Workbook
from openpyxl.chart import BarChart, PieChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "inference_12.parquet"
SEGMENTS_FILE = PROJECT_ROOT / "data" / "external" / "segments" / "combined" / "segments_mapping.csv"
STATIONS_FILE = PROJECT_ROOT / "data" / "raw" / "rp_stations.parquet"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models" / "current"
ARTIFACTS_FILE = MODEL_DIR / "artifacts_v4.json"
MODEL_FILE = MODEL_DIR / "final_model_v4.cbm"

ALERTS_DIR = PROJECT_ROOT / "outputs" / "alerts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

TARGET_DATES = [
    date(2026, 4, 13),
    date(2026, 4, 14),
    date(2026, 4, 15),
    date(2026, 4, 16),
]

WHITE = "FFFFFFFF"
DARK = "FF2F4F4F"


def header_style(cell, bg=DARK):
    cell.font = Font(bold=True, color="FFFFFFFF", name="Arial", size=10)
    cell.fill = PatternFill("solid", start_color=bg)
    cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def border_cell(cell):
    thin = Side(style="thin", color="FF000000")
    cell.border = Border(left=thin, right=thin, top=thin, bottom=thin)


def data_cell(cell, value, bg=WHITE, bold=False, size=10, align="center"):
    cell.value = value
    cell.font = Font(name="Arial", size=size, bold=bold)
    cell.fill = PatternFill("solid", start_color=bg)
    cell.alignment = Alignment(horizontal=align, vertical="center")
    border_cell(cell)


def read_segments_csv(path: Path) -> pl.DataFrame:
    try:
        df = pl.read_csv(path)
        if {"user_id", "segment", "name_segment"}.issubset(set(df.columns)):
            return df
    except Exception:
        pass

    df = pl.read_csv(path, separator=";")
    return df


def load_artifacts():
    with open(ARTIFACTS_FILE, "r", encoding="utf-8") as f:
        artifacts = json.load(f)

    feature_cols = artifacts["feature_cols"]
    cat_features = artifacts["cat_features"]
    c_global = artifacts["C_GLOBAL"]
    c_by_segment = artifacts["c_by_segment"]

    print("✓ artifacts loaded:")
    print(f"  feature_cols: {len(feature_cols)}")
    print(f"  C_GLOBAL: {c_global:.4f}")

    return feature_cols, cat_features, c_global, c_by_segment


def load_base_data() -> pl.DataFrame:
    needed_cols = [
        "purchase_id",
        "user_id",
        "station_id",
        "operator_id",
        "created_at",
        "created_date",
        "fuel_type_id",
        "volume",
        "source_amount",
        "amount_bonuses",
    ]

    df = (
        pl.read_parquet(RAW_FILE, columns=needed_cols)
        .with_columns([
            pl.col("amount_bonuses").fill_null(0),
            pl.col("created_date").str.to_date("%Y-%m-%d").alias("created_date"),
            pl.col("created_at").str.to_datetime("%Y-%m-%d %H:%M:%S").alias("created_at"),
        ])
        .filter(
            pl.col("station_id").is_not_null()
            & pl.col("operator_id").is_not_null()
            & pl.col("fuel_type_id").is_not_null()
            & pl.col("volume").gt(0)
        )
    )

    print(f"✓ Loaded: {len(df):,} строк")
    print(f"  Period: {df['created_date'].min()} — {df['created_date'].max()}")
    return df


def add_base_features(df: pl.DataFrame) -> pl.DataFrame:
    df = (
        df.lazy()
        .sort(["user_id", "created_at"])
        .with_columns([
            pl.col("created_at").diff().over("user_id").dt.total_seconds().fill_null(99999).alias("gap_sec"),
            pl.col("amount_bonuses").log1p().alias("log_amount_bonuses"),
            (pl.col("amount_bonuses") / (pl.col("source_amount") + 1)).alias("bonus_amount_ratio"),
        ])
        .with_columns(
            (pl.col("gap_sec") < 120).cast(pl.Int8).alias("impossible_gap")
        )
        .collect()
    )

    print("✓ gap_sec and base features added")
    return df


def add_segments(df: pl.DataFrame) -> pl.DataFrame:
    segments = (
        read_segments_csv(SEGMENTS_FILE)
        .select(["user_id", "segment", "name_segment"])
        .with_columns([
            pl.col("user_id").cast(pl.Int64),
            pl.col("segment").cast(pl.Int8),
        ])
    )

    df = (
        df.with_columns(pl.col("user_id").cast(pl.Int64))
        .join(segments, on="user_id", how="left")
        .with_columns([
            pl.col("segment").fill_null(-1).cast(pl.Int8),
            pl.col("name_segment").fill_null("Unknown"),
        ])
    )

    del segments
    gc.collect()
    print("✓ Segments added")
    return df


def build_daily_features(df: pl.DataFrame) -> pl.DataFrame:
    daily = (
        df.group_by(["user_id", "created_date"])
        .agg([
            pl.col("purchase_id").count().alias("daily_txn_count"),
            pl.col("volume").sum().alias("daily_volume"),
            pl.col("volume").max().alias("daily_max_volume"),
            pl.col("amount_bonuses").sum().alias("daily_bonus"),
            pl.col("fuel_type_id").n_unique().alias("daily_unique_fuels"),
        ])
        .sort(["user_id", "created_date"])
    )

    print(f"✓ Daily agg: {len(daily):,} строк")

    def rolling_time_window(daily_df: pl.DataFrame, days: int, label: str) -> pl.DataFrame:
        rolled = (
            daily_df
            .sort(["user_id", "created_date"])
            .group_by_dynamic(
                "created_date",
                every="1d",
                period=f"{days}d",
                offset=f"-{days+1}d",
                closed="left",
                group_by="user_id",
            )
            .agg([
                pl.col("daily_txn_count").sum().alias(f"txn_count_{label}"),
                pl.col("daily_volume").sum().alias(f"volume_{label}"),
                pl.col("daily_max_volume").max().alias(f"max_volume_{label}"),
                pl.col("daily_bonus").sum().alias(f"bonus_earned_{label}"),
                pl.col("daily_unique_fuels").max().alias(f"unique_fuels_{label}"),
            ])
        )
        real_dates = daily_df.select(["user_id", "created_date"]).unique()
        rolled = rolled.join(real_dates, on=["user_id", "created_date"], how="inner")
        print(f"  Rolling {label}: {len(rolled):,} строк")
        return rolled

    roll_7d = rolling_time_window(daily, 7, "7d")
    roll_30d = rolling_time_window(daily, 30, "30d")

    daily_features = (
        daily.join(roll_7d, on=["user_id", "created_date"], how="left")
        .join(roll_30d, on=["user_id", "created_date"], how="left")
        .with_columns([
            (pl.col("volume_7d") / 7).alias("volume_per_day_7d"),
            (pl.col("volume_30d") / 30).alias("volume_per_day_30d"),
        ])
        .select([
            "user_id",
            "created_date",
            "txn_count_7d",
            "max_volume_30d",
            "unique_fuels_7d",
            "volume_per_day_7d",
            "volume_per_day_30d",
            "bonus_earned_7d",
            "bonus_earned_30d",
        ])
    )

    del roll_7d, roll_30d, daily
    gc.collect()
    print("✓ Rolling features ready")
    return daily_features


def build_expanding_features(df: pl.DataFrame) -> pl.DataFrame:
    df_exp = (
        df.select(["purchase_id", "user_id", "created_at", "station_id", "volume", "source_amount"])
        .to_pandas()
        .sort_values(["user_id", "created_at"])
        .reset_index(drop=True)
    )

    def fast_expanding_all(df_input: pd.DataFrame):
        n = len(df_input)
        avg_volume = np.full(n, np.nan, dtype=np.float32)
        tenure_days = np.zeros(n, dtype=np.float32)
        txn_count = np.zeros(n, dtype=np.int32)
        station_entropy = np.full(n, np.nan, dtype=np.float32)
        amount_consistency = np.full(n, np.nan, dtype=np.float32)

        user_state = {}
        user_ids = df_input["user_id"].values
        volumes = df_input["volume"].values
        src_amounts = df_input["source_amount"].values
        stations = df_input["station_id"].values
        timestamps = df_input["created_at"].values

        for i in range(n):
            uid = user_ids[i]
            if uid not in user_state:
                user_state[uid] = {
                    "count": 0,
                    "sum_v": 0.0,
                    "first_ts": timestamps[i],
                    "station_counts": {},
                    "amount_list": [],
                }

            s = user_state[uid]
            cnt = s["count"]

            txn_count[i] = cnt
            tenure_days[i] = (timestamps[i] - s["first_ts"]) / np.timedelta64(1, "D")

            if cnt > 0:
                avg_volume[i] = s["sum_v"] / cnt

            if len(s["station_counts"]) > 1:
                total_visits = sum(s["station_counts"].values())
                probs = np.array(list(s["station_counts"].values())) / total_visits
                station_entropy[i] = -np.sum(probs * np.log2(probs + 1e-10))
            elif len(s["station_counts"]) == 1:
                station_entropy[i] = 0.0

            if len(s["amount_list"]) >= 3:
                amt_arr = np.array(s["amount_list"][-10:])
                amt_mean = amt_arr.mean()
                if amt_mean > 0:
                    amount_consistency[i] = amt_arr.std() / amt_mean

            s["count"] += 1
            s["sum_v"] += float(volumes[i])
            sid = stations[i]
            s["station_counts"][sid] = s["station_counts"].get(sid, 0) + 1
            s["amount_list"].append(float(src_amounts[i]))
            if len(s["amount_list"]) > 10:
                s["amount_list"] = s["amount_list"][-10:]

            if (i + 1) % 1_000_000 == 0:
                print(f"  {i+1:,} / {n:,} ({(i+1)/n*100:.0f}%)")

        return txn_count, avg_volume, tenure_days, station_entropy, amount_consistency

    print(f"Expanding: {len(df_exp):,} lines...")
    txn_count, avg_volume, tenure_days, station_entropy, amount_consistency = fast_expanding_all(df_exp)

    expanding = pl.from_pandas(pd.DataFrame({
        "purchase_id": df_exp["purchase_id"],
        "user_txn_count_sofar": txn_count,
        "user_avg_volume_sofar": avg_volume,
        "user_tenure_days": tenure_days,
        "user_station_entropy": station_entropy,
        "amount_consistency": amount_consistency,
    }))

    del df_exp, txn_count, avg_volume, tenure_days, station_entropy, amount_consistency
    gc.collect()
    print("✓ Expanding features ready")
    return expanding


def build_final_dataset(df: pl.DataFrame, daily_features: pl.DataFrame, expanding: pl.DataFrame) -> pl.DataFrame:
    roll_fill_cols = [
        "txn_count_7d",
        "max_volume_30d",
        "unique_fuels_7d",
        "volume_per_day_7d",
        "volume_per_day_30d",
        "bonus_earned_7d",
        "bonus_earned_30d",
    ]
    expanding_fill_cols = [
        "user_txn_count_sofar",
        "user_avg_volume_sofar",
        "user_tenure_days",
        "user_station_entropy",
        "amount_consistency",
    ]

    df_final = (
        df.join(daily_features, on=["user_id", "created_date"], how="left")
        .with_columns([pl.col(c).fill_null(0) for c in roll_fill_cols])
        .join(expanding, on="purchase_id", how="left")
        .with_columns([pl.col(c).fill_null(0) for c in expanding_fill_cols])
        .with_columns(
            pl.when(pl.col("user_tenure_days") > 7)
            .then(
                pl.col("txn_count_7d")
                / (pl.col("user_txn_count_sofar") / pl.col("user_tenure_days") * 7).clip(0.1, None)
            )
            .otherwise(1.0)
            .clip(0.0, 20.0)
            .alias("frequency_ratio_7d")
        )
    )

    del daily_features, expanding, df
    gc.collect()
    print(f"✓ df_final: {len(df_final):,} lines")
    return df_final


def score_single_date(
    df_final: pl.DataFrame,
    target_date: date,
    feature_cols: list[str],
    cat_features: list[str],
    c_global: float,
    c_by_segment: dict,
) -> pl.DataFrame:
    final_model = CatBoostClassifier()
    final_model.load_model(str(MODEL_FILE))
    print("✓ Model loaded")

    df_date = df_final.filter(pl.col("created_date") == target_date)
    print(f"Records for {target_date}: {len(df_date):,}")

    df_pd = df_date.to_pandas()

    if cat_features:
        for col in cat_features:
            df_pd[col] = df_pd[col].fillna("nan").astype(str)

    scores = final_model.predict_proba(df_pd[feature_cols])[:, 1]
    df_pd["pu_proba"] = scores
    df_pd["c_local"] = df_pd["segment"].astype(str).map(c_by_segment).fillna(c_global)
    df_pd["fraud_score"] = (df_pd["pu_proba"] / df_pd["c_local"]).clip(0, 1)

    df_scored = pl.from_pandas(df_pd).sort(["user_id", "created_at"])

    df_scored = (
        df_scored
        .with_columns([
            (pl.col("volume") > 1000).cast(pl.Int8).alias("rule_high_amount"),
            pl.col("purchase_id").count().over(["user_id", "created_date"]).alias("_daily_cnt"),
        ])
        .with_columns([
            (pl.col("_daily_cnt") > 5).cast(pl.Int8).alias("rule_high_frequency_day"),
            pl.when(pl.col("fraud_score") >= 0.9).then(pl.lit("HIGH"))
            .when(pl.col("fraud_score") >= 0.5).then(pl.lit("MEDIUM"))
            .otherwise(pl.lit("LOW")).alias("AI_scoring"),
        ])
        .drop("_daily_cnt")
    )

    alerts = (
        df_scored
        .filter(pl.col("fraud_score") >= 0.5)
        .sort(["AI_scoring", "fraud_score"], descending=[False, True])
    )

    return alerts


def save_alerts(alerts: pl.DataFrame, target_date: date) -> Path:
    output_cols = [
        "purchase_id",
        "user_id",
        "station_id",
        "operator_id",
        "created_at",
        "created_date",
        "amount_bonuses",
        "source_amount",
        "volume",
        "gap_sec",
        "txn_count_7d",
        "amount_consistency",
        "rule_high_frequency_day",
        "rule_high_amount",
        "AI_scoring",
        "fraud_score",
    ]

    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ALERTS_DIR / f"alerts_{target_date}.csv"
    alerts.select(output_cols).write_csv(out_path, include_bom=True)

    print(f"\n✓ Saved: {out_path.name}")
    print(f"Alerts:            {len(alerts):,}")
    print(f"  HIGH:             {(alerts['AI_scoring'] == 'HIGH').sum():,}")
    print(f"  MEDIUM:           {(alerts['AI_scoring'] == 'MEDIUM').sum():,}")
    print(f"Bonuses at risk: {alerts['amount_bonuses'].sum():,.0f}")

    return out_path


def build_excel_report(alerts_csv_path: Path, target_date: date):
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    stations_pd = (
        pl.read_parquet(STATIONS_FILE)
        .select(["station_id", "name", "address"])
        .unique(subset=["station_id"])
        .to_pandas()
    )
    stations_pd["station_id"] = stations_pd["station_id"].astype(str)

    df_pd = pl.read_csv(alerts_csv_path).to_pandas()
    if df_pd.empty:
        print(f"⚠ No alerts for {target_date}, Excel report not created")
        return

    df_pd["station_id"] = df_pd["station_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    df_pd = df_pd.merge(stations_pd, on="station_id", how="left")
    df_pd = df_pd.drop_duplicates(subset=["purchase_id"], keep="first")
    df_pd["name"] = df_pd["name"].fillna("Not found")
    df_pd["address"] = df_pd["address"].fillna("Not found")

    df_pd["Type_anomaly"] = df_pd.apply(
        lambda r:
        "Many transactions per day" if r.get("rule_high_frequency_day", 0) == 1
        else "Very large volume" if r.get("rule_high_amount", 0) == 1
        else "Suspicious pattern" if r["fraud_score"] > 0.95
        else "Anomalous activity" if r["fraud_score"] > 0.80
        else "Possible anomaly",
        axis=1,
    )

    high_n = (df_pd["AI_scoring"] == "HIGH").sum()
    medium_n = (df_pd["AI_scoring"] == "MEDIUM").sum()
    bonuses = df_pd["amount_bonuses"].sum()

    azs_all = (
        df_pd.groupby("station_id")
        .agg(
            name=("name", "first"),
            address=("address", "first"),
            Cases=("purchase_id", "count"),
            HIGH=("AI_scoring", lambda x: (x == "HIGH").sum()),
            MEDIUM=("AI_scoring", lambda x: (x == "MEDIUM").sum()),
            Bonuses=("amount_bonuses", "sum"),
            Users=("user_id", "nunique"),
        )
        .sort_values("Bonuses at risk", ascending=False)
        .reset_index()
    )

    wb = Workbook()

    # Лист 1
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.sheet_view.showGridLines = False

    ws1.merge_cells("A1:F1")
    ws1["A1"] = f"ANTI-FRAUD REPORT — {target_date}"
    ws1["A1"].font = Font(bold=True, size=14, name="Arial", color="FFFFFFFF")
    ws1["A1"].fill = PatternFill("solid", start_color=DARK)
    ws1["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws1.row_dimensions[1].height = 30

    metrics = [
        ("Total alerts", len(df_pd), WHITE),
        ("HIGH priority", high_n, "FFFFCCCC"),
        ("MEDIUM priority", medium_n, "FFFFFF99"),
        ("Bonuses at risk", f"{bonuses:,.0f}", "FFE6F3FF"),
    ]

    for col, w in zip(["A", "B"], [25, 20]):
        ws1.column_dimensions[col].width = w

    ws1["A3"] = "Metric"
    ws1["B3"] = "Value"
    header_style(ws1["A3"])
    header_style(ws1["B3"])

    for i, (name, val, color) in enumerate(metrics, start=4):
        ws1[f"A{i}"] = name
        ws1[f"B{i}"] = val
        ws1[f"A{i}"].font = Font(bold=True, name="Arial", size=10)
        ws1[f"B{i}"].font = Font(bold=True, name="Arial", size=11)
        ws1[f"B{i}"].fill = PatternFill("solid", start_color=color)
        ws1[f"B{i}"].alignment = Alignment(horizontal="center")
        border_cell(ws1[f"A{i}"])
        border_cell(ws1[f"B{i}"])

    ws1.merge_cells("A9:F9")
    ws1["A9"] = "TOP-5 Gas Stations by Damage"
    ws1["A9"].font = Font(bold=True, size=11, name="Arial")

    azs_headers = ["Station ID", "Name", "Cases", "HIGH", "MEDIUM", "Bonuses"]
    for j, h in enumerate(azs_headers, start=1):
        header_style(ws1.cell(row=10, column=j, value=h))

    for i, row in azs_all.head(5).iterrows():
        r = 11 + i
        for j, v in enumerate([
            row["station_id"], row["name"], row["Cases"],
            row["HIGH"], row["MEDIUM"], f"{row['Bonuses']:,.0f}"
        ], start=1):
            data_cell(ws1.cell(row=r, column=j), v)

    for col, w in zip(["A", "B", "C", "D", "E", "F"], [10, 25, 10, 8, 8, 15]):
        ws1.column_dimensions[col].width = w

    # Лист 2
    ws2 = wb.create_sheet("Detailed Alerts")
    ws2.sheet_view.showGridLines = False

    headers_ru = [
        "Priority", "AI Confidence", "Anomaly Type",
        "Date/Time", "Station ID", "Station Name", "Station Address",
        "Operator", "Client", "Transaction ID",
        "Bonuses", "Amount (som)", "Volume (l)",
        "Interval (sec)", "Refills in 7d", "Amount Homogeneity",
        "Many per Day", "Large Volume",
    ]
    for j, h in enumerate(headers_ru, start=1):
        header_style(ws2.cell(row=1, column=j, value=h))

    df_sorted = df_pd.sort_values(["AI_scoring", "fraud_score"], ascending=[True, False]).reset_index(drop=True)

    for i, row in df_sorted.iterrows():
        r = i + 2
        priority = row.get("AI_scoring", "")
        bg = "FFFFCCCC" if priority == "HIGH" else "FFFFFF99" if priority == "MEDIUM" else WHITE

        vals = [
            priority,
            f"{row['fraud_score'] * 100:.0f}%",
            row.get("Anomaly Type", ""),
            str(row["created_at"])[:19],
            row["station_id"],
            row["name"],
            row["address"],
            row["operator_id"],
            row["user_id"],
            row["purchase_id"],
            round(float(row["amount_bonuses"]), 2),
            round(float(row["source_amount"]), 2),
            round(float(row["volume"]), 2),
            int(row["gap_sec"]),
            int(row["txn_count_7d"]),
            round(float(row["amount_consistency"]), 3),
            int(row.get("rule_high_frequency_day", 0)),
            int(row.get("rule_high_amount", 0)),
        ]
        for j, v in enumerate(vals, start=1):
            data_cell(ws2.cell(row=r, column=j), v, bg=bg, size=9)

    for j, w in enumerate([12, 14, 22, 18, 8, 25, 30, 10, 12, 14, 10, 12, 10, 14, 13, 16, 12, 12], start=1):
        ws2.column_dimensions[get_column_letter(j)].width = w
    ws2.freeze_panes = "A2"

    # Лист 3
    ws3 = wb.create_sheet("By Gas Stations")
    ws3.sheet_view.showGridLines = False

    for j, h in enumerate(["Station ID", "Name", "Address", "Cases", "HIGH", "MEDIUM", "Bonuses", "Users"], start=1):
        header_style(ws3.cell(row=1, column=j, value=h))

    for i, row in azs_all.iterrows():
        r = i + 2
        bg = "FFFFEEEE" if row["HIGH"] > 0 else WHITE
        for j, v in enumerate([
            row["station_id"], row["name"], row["address"],
            row["Cases"], row["HIGH"], row["MEDIUM"],
            round(row["Bonuses"], 0), row["Users"]
        ], start=1):
            data_cell(ws3.cell(row=r, column=j), v, bg=bg)

    for col, w in zip(["A", "B", "C", "D", "E", "F", "G", "H"], [10, 22, 30, 10, 8, 8, 15, 12]):
        ws3.column_dimensions[col].width = w
    ws3.freeze_panes = "A2"

    # Лист 4
    ws4 = wb.create_sheet("Visualization")
    ws4.sheet_view.showGridLines = False

    ws4.merge_cells("A1:N1")
    ws4["A1"] = f"Visualization of Fraud — {target_date}"
    ws4["A1"].font = Font(bold=True, size=13, name="Arial", color="FFFFFFFF")
    ws4["A1"].fill = PatternFill("solid", start_color=DARK)
    ws4["A1"].alignment = Alignment(horizontal="center", vertical="center")
    ws4.row_dimensions[1].height = 28

    top10 = azs_all.head(10).reset_index(drop=True)
    header_style(ws4.cell(row=3, column=1, value="Название АЗС"))
    header_style(ws4.cell(row=3, column=2, value="Бонусов"))
    for i, row in top10.iterrows():
        ws4.cell(row=i + 4, column=1, value=row["name"])
        ws4.cell(row=i + 4, column=2, value=round(row["Бонусов"], 0))

    chart1 = BarChart()
    chart1.type = "bar"
    chart1.title = "Top-10 Gas Stations by Bonuses at Risk"
    chart1.style = 10
    chart1.width = 20
    chart1.height = 12
    chart1.add_data(Reference(ws4, min_col=2, min_row=3, max_row=13), titles_from_data=True)
    chart1.set_categories(Reference(ws4, min_col=1, min_row=4, max_row=13))
    chart1.series[0].graphicalProperties.solidFill = "4472C4"
    ws4.add_chart(chart1, "D3")

    df_pd["_hour"] = pd.to_datetime(df_pd["created_at"]).dt.hour
    hour_data = df_pd.groupby(["_hour", "AI_scoring"]).size().unstack(fill_value=0).reset_index()

    for j, h in enumerate(["Hour", "HIGH", "MEDIUM"], start=1):
        header_style(ws4.cell(row=16, column=j, value=h))
    for i, row in hour_data.iterrows():
        ws4.cell(row=i + 17, column=1, value=int(row["_hour"]))
        ws4.cell(row=i + 17, column=2, value=int(row.get("HIGH", 0)))
        ws4.cell(row=i + 17, column=3, value=int(row.get("MEDIUM", 0)))

    n_hours = len(hour_data)
    chart2 = BarChart()
    chart2.title = "Alerts by Hour of the Day"
    chart2.style = 10
    chart2.width = 20
    chart2.height = 12
    chart2.add_data(Reference(ws4, min_col=2, min_row=16, max_col=3, max_row=16 + n_hours), titles_from_data=True)
    chart2.set_categories(Reference(ws4, min_col=1, min_row=17, max_row=16 + n_hours))
    chart2.series[0].graphicalProperties.solidFill = "FF0000"
    chart2.series[1].graphicalProperties.solidFill = "FFC000"
    ws4.add_chart(chart2, "D16")

    type_data = df_pd["Anomaly Type"].value_counts().reset_index()
    type_data.columns = ["Type", "Count"]
    header_style(ws4.cell(row=32, column=1, value="Anomaly Type"))
    header_style(ws4.cell(row=32, column=2, value="Count"))
    for i, row in type_data.iterrows():
        ws4.cell(row=i + 33, column=1, value=row["Type"])
        ws4.cell(row=i + 33, column=2, value=int(row["Count"]))

    n_types = len(type_data)
    chart3 = PieChart()
    chart3.title = "Distribution by Anomaly Type"
    chart3.style = 10
    chart3.width = 20
    chart3.height = 12
    chart3.add_data(Reference(ws4, min_col=2, min_row=32, max_row=32 + n_types), titles_from_data=True)
    chart3.set_categories(Reference(ws4, min_col=1, min_row=33, max_row=32 + n_types))
    ws4.add_chart(chart3, "D32")

    for col, w in zip(["A", "B", "C"], [25, 12, 12]):
        ws4.column_dimensions[col].width = w

    out = REPORTS_DIR / f"Fraud_report_{target_date}.xlsx"
    wb.save(out)
    print(f"✓ {target_date}: {len(df_pd):,} alerts → {out.name}")


def main():
    for p in [RAW_FILE, SEGMENTS_FILE, STATIONS_FILE, ARTIFACTS_FILE, MODEL_FILE]:
        if not p.exists():
            raise FileNotFoundError(f"File not found: {p}")

    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    feature_cols, cat_features, c_global, c_by_segment = load_artifacts()

    df = load_base_data()
    df = add_base_features(df)
    df = add_segments(df)

    daily_features = build_daily_features(df)
    expanding = build_expanding_features(df)
    df_final = build_final_dataset(df, daily_features, expanding)

    for target_date in TARGET_DATES:
        print("\n" + "=" * 70)
        print(f"PROCESSING DATE: {target_date}")
        print("=" * 70)

        alerts = score_single_date(
            df_final=df_final,
            target_date=target_date,
            feature_cols=feature_cols,
            cat_features=cat_features,
            c_global=c_global,
            c_by_segment=c_by_segment,
        )

        alerts_csv_path = save_alerts(alerts, target_date)
        build_excel_report(alerts_csv_path, target_date)

    print("\n✅ All files are ready!")


if __name__ == "__main__":
    main()