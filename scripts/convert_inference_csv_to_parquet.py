from pathlib import Path
import csv
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_CSV = PROJECT_ROOT / "data" / "raw" / "rp_fraud_inference_apr_2026.csv"
OUTPUT_PARQUET = PROJECT_ROOT / "data" / "raw" / "inference_apr_2026.parquet"

REQUIRED_COLS = [
    "purchase_id",
    "user_id",
    "created_at",
    "volume",
    "price",
    "fuel_type_id",
    "station_id",
    "station_region_id",
    "station_name",
    "amount_bonuses",
]

OPTIONAL_COLS = [
    "HASHUSERID",
    "operator_id",
    "created_date",
    "source_amount",
]


def detect_delimiter(file_path: Path) -> str:
    with open(file_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
    return dialect.delimiter


def main():
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Не найден CSV: {INPUT_CSV}")

    sep = detect_delimiter(INPUT_CSV)
    print(f"Detected delimiter: {repr(sep)}")

    df = pl.read_csv(
        INPUT_CSV,
        separator=sep,
        infer_schema_length=10000,
        try_parse_dates=False,
        ignore_errors=False,
    )

    print(f"Rows read: {df.height:,}")
    print(f"Columns: {df.columns}")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"In CSV, the following required columns are missing: {missing}")

    # we'll leave 'created_at' as string, as in the old inference_12.parquet, to avoid issues with timezone parsing in Polars
    # amount_bonuses can be null
    if "amount_bonuses" in df.columns:
        df = df.with_columns(
            pl.col("amount_bonuses").fill_null(0)
        )

    OUTPUT_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(OUTPUT_PARQUET)

    print(f"\n✓ Parquet saved: {OUTPUT_PARQUET}")
    print(f"Rows: {df.height:,}")
    print(f"Columns: {df.width:,}")

    print("\nCheck of required columns:")
    for c in REQUIRED_COLS:
        print(f"  ✓ {c}")

    present_optional = [c for c in OPTIONAL_COLS if c in df.columns]
    print(f"\nAdditional columns found: {present_optional}")


if __name__ == "__main__":
    main()