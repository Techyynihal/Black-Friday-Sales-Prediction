"""Score purchase scenarios from CSV using the exported XGBoost trees."""
import argparse
import json
import math
from pathlib import Path
import struct

import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL = json.loads((ROOT / "models.js").read_text().strip().removeprefix("const salesModel = ").removesuffix(";"))


def number(row, key, low, high, integer=True):
    value = row.get(key)
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or not low <= value <= high
            or (integer and value != int(value))):
        raise ValueError(f"Check {key}: expected {'integer' if integer else 'number'} from {low} to {high}")
    return int(value) if integer else value


def encode(row):
    category = number(row, "category", 1, 20)
    count = number(row, "category_count", 1, 3)
    cm = MODEL["categories"][str(category)]
    n = number(row, "customer_count", 0, 10000)
    k = number(row, "product_count", 0, 10000)
    mean = MODEL["mean"]
    customer = number(row, "customer_mean", 1, 24000, False) if n else mean
    product = number(row, "product_mean", 1, 24000, False) if k else cm
    return [category, count, cm, n, customer, k, product,
            (customer*n + 5*mean)/(n+5), (product*k + 3*cm)/(k+3)]


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def predict(row):
    values = list(map(f32, encode(row)))
    result = MODEL["base"]
    for node in MODEL["trees"]:
        while isinstance(node, list):
            i, threshold, left, right = node
            node = left if values[i] < f32(threshold) else right
        result = f32(result + f32(node))
    return max(0, result)


def forecast(rows):
    if rows.empty:
        raise ValueError("No scenarios to score.")
    result = []
    for row in rows.to_dict("records"):
        price = predict(row)
        volume = number(row, "transactions", 1, 1000000)
        result.append(dict(per_purchase=price, transactions=volume, total=price*volume))
    return pd.DataFrame(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    try:
        output = forecast(pd.read_csv(args.file))
        print(output.round(2).to_string(index=False))
        print(f"Combined sales: {output.total.sum():,.2f} purchase units")
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))
