from pathlib import Path
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INFERENCE_FILE = PROJECT_ROOT / "data" / "raw" / "inference_12.parquet"
STATIONS_FILE = PROJECT_ROOT / "data" / "raw" / "rp_stations.parquet"
SEGMENTS_FILE = PROJECT_ROOT / "data" / "external" / "segments" / "combined" / "segments_mapping.csv"

DATES_TO_CHECK = ["2026-04-13", "2026-04-14", "2026-04-15", "2026-04-16"]


def find_station_name_col(df: pl.DataFrame) -> str | None:
    candidates = ["name", "station_name", "NAME", "StationName"]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def main():
    print("=== CHECK INPUTS ===")
    print(f"INFERENCE_FILE: {INFERENCE_FILE}")
    print(f"STATIONS_FILE:  {STATIONS_FILE}")
    print(f"SEGMENTS_FILE:  {SEGMENTS_FILE}")

    if not INFERENCE_FILE.exists():
        raise FileNotFoundError(f"File not found: {INFERENCE_FILE}")
    if not STATIONS_FILE.exists():
        raise FileNotFoundError(f"File not found: {STATIONS_FILE}")
    if not SEGMENTS_FILE.exists():
        raise FileNotFoundError(f"File not found: {SEGMENTS_FILE}")

    seg = pl.read_csv(SEGMENTS_FILE)
    print("\n[1] SEGMENTS")
    print(f"Lines: {seg.height:,}")
    print(f"Columns: {seg.columns}")

    stations = pl.read_parquet(STATIONS_FILE)
    station_name_col = find_station_name_col(stations)

    print("\n[2] STATIONS")
    print(f"Lines: {stations.height:,}")
    print(f"Columns: {stations.columns}")
    print(f"Column with station name: {station_name_col}")

    needed_cols = ["created_at", "user_id", "station_id"]
    inf_schema = pl.scan_parquet(INFERENCE_FILE).collect_schema().names()

    missing_cols = [c for c in needed_cols if c not in inf_schema]
    if missing_cols:
        raise ValueError(f"In inference file, the following required columns are missing: {missing_cols}")

    inf_all = (
        pl.scan_parquet(INFERENCE_FILE)
        .select(needed_cols)
        .with_columns(
            pl.col("created_at")
            .str.strptime(pl.Datetime, format="%Y-%m-%d %H:%M:%S", strict=False)
            .alias("created_at")
        )
        .collect()
    )

    print("\n[3] DATETIME PARSE")
    print(f"Total lines: {inf_all.height:,}")
    print(f"Null after parse: {inf_all['created_at'].null_count():,}")

    inf_all = inf_all.with_columns(
        pl.col("created_at").dt.strftime("%Y-%m-%d").alias("date")
    )

    date_stats = (
        inf_all.group_by("date")
        .agg(
            pl.len().alias("rows"),
            pl.col("user_id").n_unique().alias("uniq_users"),
            pl.col("station_id").n_unique().alias("uniq_stations"),
        )
        .sort("date")
    )

    print("\n[4] FULL DATE RANGE")
    print(f"Minimum date: {date_stats['date'].min()}")
    print(f"Maximum date: {date_stats['date'].max()}")

    print("\nLast 15 available dates:")
    print(date_stats.tail(15))

    inf = date_stats.filter(pl.col("date").is_in(DATES_TO_CHECK))

    print("\n[5] REQUESTED DATES")
    if inf.is_empty():
        print("No data available for the requested dates 2026-04-13 ... 2026-04-16")
    else:
        print(inf)

    print("\n✓ Check completed")


if __name__ == "__main__":
    main()