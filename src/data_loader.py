
"""Download and load the NASA C-MAPSS dataset."""

from pathlib import Path
import zipfile

import pandas as pd
import requests


BASE_URL = (
   "https://zenodo.org/records/15346912/files/"
    "CMAPSSData.zip?download=1"
)

DATA_DIR = Path("data/raw")

COLUMN_NAMES = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def download_dataset() -> Path:
    """Download and extract the C-MAPSS dataset."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = DATA_DIR / "CMAPSSData.zip"

    if not zip_path.exists():
        print("Downloading NASA C-MAPSS dataset...")

        response = requests.get(BASE_URL, timeout=120)
        response.raise_for_status()

        zip_path.write_bytes(response.content)

    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(DATA_DIR)

    print("Dataset downloaded and extracted.")
    return DATA_DIR


def load_dataset(dataset: str = "FD001") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and test data for a C-MAPSS subset."""

    if dataset not in {"FD001", "FD002", "FD003", "FD004"}:
        raise ValueError("Dataset must be FD001, FD002, FD003 or FD004.")

    train_path = DATA_DIR / f"train_{dataset}.txt"
    test_path = DATA_DIR / f"test_{dataset}.txt"

    if not train_path.exists() or not test_path.exists():
        download_dataset()

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Could not find {dataset} files in {DATA_DIR}"
        )

    train = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
    )

    test = pd.read_csv(
        test_path,
        sep=r"\s+",
        header=None,
        names=COLUMN_NAMES,
    )

    return train, test
