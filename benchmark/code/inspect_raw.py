"""Quick look at the raw files (schema, time step, coverage). Usage: python -I inspect_raw.py <data_root>"""
import sys, gzip
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1])

# SDWPF
p = root / "sdwpf" / "sdwpf_2001_2112_full.parquet"
df = pd.read_parquet(p)
print("SDWPF shape", df.shape)
print(df.dtypes)
print(df.head(3).to_string())
print("turbines", df.iloc[:, 0].nunique())

# NDBC
for y in (2024, 2025):
    f = root / "ndbc_44025" / f"44025h{y}.txt.gz"
    with gzip.open(f, "rt") as fh:
        lines = [next(fh) for _ in range(6)]
    print(f.name, "".join(lines))
