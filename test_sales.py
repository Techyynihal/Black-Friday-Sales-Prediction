import json
import unittest

import pandas as pd

from features import features, history
from predict import MODEL, ROOT, encode, forecast, predict


class Tests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(ROOT / "example.csv")
        self.row = self.data.to_dict("records")[0]

    def test_reference(self):
        cases = json.loads((ROOT / "reference.json").read_text())
        self.assertEqual(len(cases), 100)
        for case in cases:
            self.assertAlmostEqual(predict(case), case["expected"], delta=.01)

    def test_unseen(self):
        x = encode(self.data.to_dict("records")[1])
        self.assertEqual(x[4], MODEL["mean"])
        self.assertEqual(x[6], MODEL["categories"]["5"])

    def test_invalid(self):
        for key, value in [("category",0), ("category_count",4), ("customer_count",1.5),
                           ("product_mean",float("nan")), ("customer_mean",0), ("product_count",-1)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                predict({**self.row, key:value})

    def test_volume(self):
        one = forecast(self.data.assign(transactions=1))
        self.assertAlmostEqual(one.total.iloc[0]*100, forecast(self.data).total.iloc[0])
        with self.assertRaises(ValueError):
            forecast(self.data.assign(transactions=0))

    def test_empty(self):
        with self.assertRaises(ValueError):
            forecast(pd.DataFrame())
        with self.assertRaises(ValueError):
            predict({})

    def test_target_isolation(self):
        reference = pd.DataFrame({"User_ID":[1,2], "Product_ID":["A","B"],
                                  "Purchase":[200,500], "Product_Category_1":[1,1]})
        hist = history(reference)
        test = reference.assign(Purchase=999, category_count=1, User_ID=3)
        pd.testing.assert_frame_equal(features(test, hist), features(test.assign(Purchase=123), hist))
        self.assertEqual(features(test, hist).customer_mean.tolist(), [350,350])
