import shutil
import kagglehub
import pandas as pd
from pathlib import Path

DATASET = "sameelie/resume-hh"
DATA_DIR = Path("data")


def main():
    DATA_DIR.mkdir(exist_ok=True)

    cache_path = Path(kagglehub.dataset_download(DATASET))

    for f in cache_path.rglob("*"):
        if f.is_file():
            shutil.copy2(f, DATA_DIR / f.name)
            print("saved:", DATA_DIR / f.name)

    for csv in DATA_DIR.glob("*.csv"):
        df = pd.read_csv(csv, sep=";")
        print(f"\n{csv.name}")
        print(df.shape)
        print(df.dtypes)
        print(df.head(3).T)
        print(df.isna().mean().round(2))

if __name__ == "__main__":
    main()
