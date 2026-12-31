"""Build spending features from a disjoint reference sample."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parent
URL = "https://www.kaggle.com/api/v1/datasets/download/sdolezel/black-friday"
DIGEST = "bd01edd2a4bb51e51576ca0b56062cbe298b9f63c0290eb617fcb00d32e56dd1"
CATS = [f"Product_Category_{i}" for i in (1, 2, 3)]


def dataset():
    path = ROOT / "data/friday.zip"
    if path.exists():
        content = path.read_bytes()
    else:
        with urlopen(URL, timeout=120) as response:
            content = response.read()
    if sha256(content).hexdigest() != DIGEST:
        raise ValueError("Check data/friday.zip. The archive differs from the training source.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(content)
    with ZipFile(path) as archive:
        rows = pd.read_csv(archive.open("train.csv")).drop_duplicates()
    rows = rows.dropna(subset=["User_ID", "Product_ID", "Purchase", CATS[0]]).copy()
    if not rows.Purchase.gt(0).all() or not rows[CATS[0]].between(1, 20).all():
        raise ValueError("Unexpected purchase or category values")
    rows["category_count"] = rows[CATS].notna().sum(axis=1)
    return rows


def history(reference):
    return {
        "mean": float(reference.Purchase.mean()),
        "users": reference.groupby("User_ID").Purchase.agg(["mean", "size"]),
        "items": reference.groupby("Product_ID").Purchase.agg(["mean", "size"]),
        "categories": reference.groupby(CATS[0]).Purchase.mean()
    }


def features(rows, hist):
    x = pd.DataFrame(index=rows.index)
    x["category"] = rows[CATS[0]]
    x["category_count"] = rows.category_count
    x["category_mean"] = x.category.map(hist["categories"]).fillna(hist["mean"])
    x["customer_count"] = rows.User_ID.map(hist["users"]["size"]).fillna(0)
    x["customer_mean"] = rows.User_ID.map(hist["users"]["mean"]).fillna(hist["mean"])
    x["product_count"] = rows.Product_ID.map(hist["items"]["size"]).fillna(0)
    x["product_mean"] = rows.Product_ID.map(hist["items"]["mean"]).fillna(x.category_mean)
    # Shrink sparse histories toward the overall customer or category average.
    x["customer_adjusted"] = (x.customer_mean*x.customer_count + 5*hist["mean"]) / (x.customer_count+5)
    x["product_adjusted"] = (x.product_mean*x.product_count + 3*x.category_mean) / (x.product_count+3)
    return x
