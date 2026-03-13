#!/usr/bin/env python3
"""Check NaN counts for specified columns in a CSV file.

Usage:
  python scripts/check_missing_columns.py dataset/Premier_League_Match.csv
"""
import argparse
import sys
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Count NaNs in CSV columns")
    p.add_argument("csv", help="Path to CSV file")
    p.add_argument("--cols", default="possession_home,possession_home,shotoff,shoton",
                   help="Comma-separated column names to check (default: possession,shotoff,shoton)")
    args = p.parse_args()

    try:
        df = pd.read_csv(args.csv)
    except Exception as e:
        print(f"Lỗi khi đọc file: {e}")
        sys.exit(2)

    cols = [c.strip() for c in args.cols.split(",") if c.strip()]
    missing = {}

    for c in cols:
        if c not in df.columns:
            print(f"Cột '{c}' không tồn tại trong file.")
            missing[c] = None
            continue
        cnt = int(df[c].isna().sum())
        missing[c] = cnt
        print(f"{c}: {cnt} hàng là NaN")

    # also print total rows that have NaN in any of the specified existing columns
    existing_cols = [c for c in cols if c in df.columns]
    if existing_cols:
        any_nan = int(df[existing_cols].isna().any(axis=1).sum())
        print(f"Tổng số hàng có NaN trong một hoặc nhiều cột đã cho: {any_nan}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
