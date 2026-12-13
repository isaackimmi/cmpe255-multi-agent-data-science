"""UCI Adult, Becker and Kohavi (1996), doi:10.24432/C5XW20, CC BY 4.0."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from ssl import SSLCertVerificationError
from subprocess import check_output
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
CACHE = Path(__file__).resolve().parent / ".cache" / "adult.zip"
HASHES = {
    "adult.zip": "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb",
    "adult.data": "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d",
    "adult.test": "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05",
}
FEATURES = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
]
COLUMNS = FEATURES + ["income"]


def _verify(name, content):
    if sha256(content).hexdigest() != HASHES[name]:
        raise ValueError(f"Checksum mismatch for {name}. Check the UCI source and {CACHE}.")


def _read(name):
    if CACHE.exists():
        archive = CACHE.read_bytes()
        _verify(CACHE.name, archive)
    else:
        try:
            with urlopen(URL, timeout=60) as response:
                archive = response.read()
        except URLError as error:
            if not isinstance(error.reason, SSLCertVerificationError):
                raise
            # macOS framework Python can lack certificates known to system curl.
            archive = check_output(["curl", "-fsSL", "--max-time", "60", URL])
        _verify(CACHE.name, archive)
        CACHE.parent.mkdir(exist_ok=True)
        with NamedTemporaryFile(dir=CACHE.parent, delete=False) as tmp:
            tmp.write(archive)
        Path(tmp.name).replace(CACHE)

    with ZipFile(BytesIO(archive)) as source:
        raw = source.read(name)
    _verify(name, raw)
    frame = pd.read_csv(
        BytesIO(raw), header=None, comment="|", skipinitialspace=True, na_values=["?"]
    )
    frame.columns = COLUMNS
    for field in frame.select_dtypes(include="object"):
        frame[field] = frame[field].str.strip().replace("?", np.nan)
    labels = frame["income"].str.removesuffix(".")
    if not labels.isin(["<=50K", ">50K"]).all():
        raise ValueError(f"Unknown or missing income label in {name}")
    frame["income"] = labels.eq(">50K").astype(int)
    return frame


def load_train():
    return _read("adult.data")


def split(df):
    train, valid = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["income"]
    )
    if not df.index.is_unique or not train.index.intersection(valid.index).empty:
        raise ValueError("Development row IDs must be unique and disjoint")
    for part in (train, valid):
        if abs(part.income.mean() - df.income.mean()) > 1 / len(part):
            raise ValueError("Stratification changed class proportions by more than one row")
    return train, valid


def load_test():
    """Read the official holdout only after critic approval and model selection."""
    return _read("adult.test")
