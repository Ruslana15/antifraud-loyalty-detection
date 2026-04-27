from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_SEGMENTS_DIR = PROJECT_ROOT / "data" / "external" / "segments" / "raw_lists"
COMBINED_DIR = PROJECT_ROOT / "data" / "external" / "segments" / "combined"
OUTPUT_FILE = COMBINED_DIR / "segments_mapping.csv"

SEGMENT_FILES = [
    ("0_razoviy.csv", 0, "One-time customers"),
    ("1_redkie_premium.csv", 1, "Rare premium checks"),
    ("2_stabilnaya_baza.csv", 2, "Stable base"),
    ("3_chempiony.csv", 3, "Champions"),
    ("4_super_chempiony.csv", 4, "Super Champions"),
    ("5_vip.csv", 5, "VIP customers"),
]


def read_single_segment_file(file_path: Path, segment_id: int, segment_name: str) -> pd.DataFrame:
    # sep=None + engine='python' позволяет автоматически понять разделитель
    df = pd.read_csv(file_path, sep=None, engine="python")

    # если колонка user_id называется не user_id, берем первую колонку
    if "user_id" not in df.columns:
        df = df.rename(columns={df.columns[0]: "user_id"})

    df = df[["user_id"]].copy()
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce")
    df = df.dropna(subset=["user_id"]).copy()
    df["user_id"] = df["user_id"].astype("int64")

    df["segment"] = segment_id
    df["name_segment"] = segment_name

    print(f"✓ {file_path.name}: {len(df):,} rows")
    return df


def main():
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)

    all_parts = []

    print("=== BUILDING SEGMENTS MAPPING ===")
    print(f"Folder with source files: {RAW_SEGMENTS_DIR}")

    for filename, segment_id, segment_name in SEGMENT_FILES:
        file_path = RAW_SEGMENTS_DIR / filename

        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        part = read_single_segment_file(file_path, segment_id, segment_name)
        all_parts.append(part)

    df_segments = pd.concat(all_parts, ignore_index=True)

    print(f"\nTotal rows before duplicate check: {len(df_segments):,}")

    duplicated_users = df_segments[df_segments.duplicated(subset=["user_id"], keep=False)].sort_values("user_id")

    if not duplicated_users.empty:
        dup_count = duplicated_users["user_id"].nunique()
        print(f"⚠ Found user_id that belong to multiple segments: {dup_count:,}")
        dup_file = COMBINED_DIR / "segments_duplicates_check.csv"
        duplicated_users.to_csv(dup_file, index=False, encoding="utf-8-sig")
        print(f"File for duplicate check saved: {dup_file}")

        # оставляем первое вхождение, чтобы был рабочий mapping
        df_segments = df_segments.drop_duplicates(subset=["user_id"], keep="first")
        print("⚠ For the final mapping, the first occurrence of each user_id has been kept")

    df_segments = df_segments.sort_values(["segment", "user_id"]).reset_index(drop=True)

    df_segments.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")
    print(f"\n✓ Final file saved: {OUTPUT_FILE}")
    print(f"Final number of customers: {len(df_segments):,}")

    print("\nDistribution by segments:")
    print(df_segments.groupby(["segment", "name_segment"]).size().reset_index(name="cnt"))


if __name__ == "__main__":
    main()