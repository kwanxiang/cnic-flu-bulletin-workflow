from pathlib import Path

import pandas as pd

from data_corrections import apply_verified_report_corrections


def main():
    base = Path(__file__).resolve().parent.parent
    csv_path = base / "data" / "processed" / "weekly_extracted.csv"
    parquet_path = base / "data" / "processed" / "weekly_extracted.parquet"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
    elif csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        raise FileNotFoundError("Missing extracted weekly dataset.")

    corrected = apply_verified_report_corrections(df)
    corrected.to_csv(csv_path, index=False)
    corrected.to_parquet(parquet_path, index=False)
    print("Verified report corrections applied to weekly_extracted.*")


if __name__ == "__main__":
    main()
