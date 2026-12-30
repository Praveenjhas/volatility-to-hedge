
from pathlib import Path
import pandas as pd


OPTIONS_DIR = Path("data/raw/options")

files = sorted(OPTIONS_DIR.glob("*.csv"))

if not files:
    raise FileNotFoundError(
        f"No CSV files found in {OPTIONS_DIR.resolve()}"
    )

print("=" * 75)
print("MARKET DATA OPTIONS FILE INSPECTION")
print("=" * 75)

for file_path in files:
    if "marketdata" not in file_path.name.lower():
        continue

    df = pd.read_csv(file_path, nrows=3)

    print(f"\nFILE: {file_path.name}")
    print("-" * 75)

    print("COLUMNS:")
    print(list(df.columns))

    print("\nFIRST THREE ROWS:")
    print(df.to_string(index=False))
