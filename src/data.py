"""Download, load and clean the Pima Indians Diabetes dataset."""
import urllib.request

import numpy as np
import pandas as pd

from config import CLEAN_DATA, DATA_URL, FEATURES, RAW_DATA, TARGET, ZERO_AS_MISSING


def download(force: bool = False) -> None:
    """Fetch the raw CSV (no header row) if it is not already present."""
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    if RAW_DATA.exists() and not force:
        return
    print(f"Downloading dataset from {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, RAW_DATA)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible zeros with NaN so the pipeline imputes them."""
    df = df.copy()
    df[ZERO_AS_MISSING] = df[ZERO_AS_MISSING].replace(0, np.nan)
    return df


def load() -> pd.DataFrame:
    """Return the cleaned dataset, building it from the raw file if needed."""
    if not CLEAN_DATA.exists():
        download()
        raw = pd.read_csv(RAW_DATA, header=None, names=FEATURES + [TARGET])
        raw.to_csv(CLEAN_DATA, index=False)
    return clean(pd.read_csv(CLEAN_DATA))


if __name__ == "__main__":
    data = load()
    print(data.shape)
    print(data.isna().sum())
    print(data[TARGET].value_counts())
