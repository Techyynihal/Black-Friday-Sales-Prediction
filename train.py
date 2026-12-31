"""Train, evaluate and export an XGBoost model for offline browser inference."""
import json

import numpy as np
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from features import CATS, ROOT, dataset, features, history


def tree(node, fields):
    if "leaf" in node:
        return node["leaf"]
    children = {child["nodeid"]: child for child in node["children"]}
    return [fields.index(node["split"]), node["split_condition"],
            tree(children[node["yes"]], fields), tree(children[node["no"]], fields)]


def catalog(reference, hist):
    result = {}
    items = reference.drop_duplicates("Product_ID").set_index("Product_ID")
    items = items.join(hist["items"])
    for category, group in items.groupby(CATS[0]):
        top = group.nlargest(3, "size")
        result[int(category)] = [
            dict(id=key, count=int(row["size"]), mean=float(row["mean"]),
                 categories=int(row["category_count"])) for key, row in top.iterrows()
        ]
    return result


def main():
    rows = dataset()
    pool, test = train_test_split(rows, test_size=.2, random_state=42)
    reference, fit = train_test_split(pool, test_size=.55, random_state=42)
    hist = history(reference)
    train_x, test_x = features(fit, hist), features(test, hist)
    base = round(hist["mean"])
    model = XGBRegressor(n_estimators=125, max_depth=5, learning_rate=.1,
                         tree_method="hist", random_state=42, base_score=base, n_jobs=3)
    model.fit(train_x, fit.Purchase)
    pred = model.predict(test_x).clip(min=0)
    actual = test.Purchase
    metrics = dict(rows=len(rows), reference=len(reference), fit=len(fit), test=len(test),
                   mae=mean_absolute_error(actual, pred), rmse=root_mean_squared_error(actual, pred),
                   r2=r2_score(actual, pred),
                   median_mae=mean_absolute_error(actual, np.full(len(test), pool.Purchase.median())),
                   category_mae=mean_absolute_error(actual, test_x.category_mean),
                   unseen_items=int((test_x.product_count == 0).sum()))
    print(metrics)
    fields = list(train_x)
    trees = [tree(json.loads(t), fields) for t in model.get_booster().get_dump(dump_format="json")]
    bundle = dict(fields=fields, base=base, mean=hist["mean"], categories=hist["categories"].to_dict(),
                  catalog=catalog(reference, hist), metrics=metrics, trees=trees)
    (ROOT / "models.js").write_text("const salesModel = " + json.dumps(bundle, separators=(",", ":")) + ";\n")
    (ROOT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    checks = test_x.iloc[:100].copy()
    checks["expected"] = pred[:100].astype(float)
    (ROOT / "reference.json").write_text(json.dumps(checks.to_dict("records"), indent=2))


if __name__ == "__main__":
    main()
