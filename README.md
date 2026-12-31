# Black Friday Sales Prediction

**[Open the interactive sales estimator](https://techyynihal.github.io/Black-Friday-Sales-Prediction/)** · [Mobile screenshot](docs/mobile.png) · [Evaluation metrics](metrics.json)

Estimate how much a customer might spend on one product using XGBoost, then explore total sales for a chosen number of similar transactions. The demo runs entirely in your browser.

![Sales estimator with a product selection, customer history and comparison chart](docs/desktop.png)

## Try a scenario

1. Choose a category and product. The demo lists up to three frequently purchased products per category from the reference data.
2. Enter a customer’s past purchase count and average spend, or select **New customer**. Select **New product** to try an item without a purchase history.
3. Enter an expected transaction count and select **Predict sales**. Compare the estimate with the category and overall reference averages.

For the default product P00025442, 25 prior customer purchases and average spend of 10,000, the model estimates **17,261.35 per purchase**. The total for 100 transactions is **1,726,134.77**, calculated before rounding. Amounts are in the original dataset’s purchase units.

The dataset lacks transaction dates. The model estimates the value of a purchase, conditional on a sale happening. Transaction volume is supplied by the user. This is a scenario calculation, not a forecast of how many shoppers will buy next year.

## Local setup

Open `index.html` locally to use the pretrained demo without a server. For Python, run these commands in a terminal with Python 3.12 installed.

```sh
git clone https://github.com/Techyynihal/Black-Friday-Sales-Prediction.git
cd Black-Friday-Sales-Prediction
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux.

```sh
python -m pip install -r requirements.txt
python predict.py example.csv
python -m unittest -v
```

The included [example.csv](example.csv) contains two scenarios. Together they produce 1,837,089.76 purchase units. For your own CSV, use one row per group of similar transactions.

| Field | Meaning | Input |
|---|---|---|
| category | Primary product category code | 1–20 |
| category_count | Number of recorded category codes | 1–3 |
| customer_count | Customer reference purchases | 0–10,000 |
| customer_mean | Average customer purchase | 1–24,000, ignored when count is 0 |
| product_count | Product reference purchases | 0–10,000 |
| product_mean | Average product purchase | 1–24,000, ignored when count is 0 |
| transactions | Assumed number of similar transactions | 1–1,000,000 |

## Data and training

Source: [Black Friday dataset on Kaggle](https://www.kaggle.com/datasets/sdolezel/black-friday). Run `python train.py` to rebuild the model. The script downloads and verifies the ZIP. If Kaggle requires sign-in, download the original archive and save it as `data/friday.zip`. The raw dataset stays outside Git. Inference works offline with the bundled model.

- **Cleaning.** [features.py](features.py) reads the labeled train.csv, removes exact duplicates and incomplete required fields, and checks positive amounts and primary categories. Missing secondary or tertiary codes reduce the category count. All 550,068 labeled rows were retained.
- **Splitting.** A seeded random split reserves 110,014 purchases for testing. Another 198,024 reference rows supply customer, product and category statistics. The remaining 242,030 transactions train the model. Neither fitted nor test transactions contribute their own targets to the averages. Customers and products can occur in multiple partitions.
- **Feature engineering.** The model uses primary category, category count and category mean, plus counts, means and smoothed averages for both customer and product. Five purchases at the global mean smooth customer estimates. Three purchases at the category mean smooth product estimates. New customers use the global average and unseen products use the category average.
- **Training.** [train.py](train.py) fits 125 XGBoost trees of maximum depth 5 with a learning rate of 0.1 and seed 42. It regenerates the tree export, metrics and 100 reference cases. Results can vary with library versions.
- **Inference.** [predict.py](predict.py) and [app.js](app.js) traverse the exported trees using float32 comparisons. Negative predictions are clipped to zero. The chart compares one estimated purchase against reference averages.

## Held-out results

| Measure | Result |
|---|---:|
| R² | 0.7391 |
| Mean absolute error (MAE) | 1,885.95 |
| Root mean squared error | 2,560.36 |
| Category-average baseline MAE | 2,308.97 |
| Constant median baseline MAE | 3,901.58 |

The model reduced MAE by about 18.3% compared with category averages. Only 111 test purchases involved products absent from the reference records. These scores give limited evidence about entirely new product launches.

## Tests

Six Python tests cover invalid inputs, empty scenarios, transaction volume, unknown histories, target isolation and XGBoost parity. Browser checks cover 20 categories, mobile layout, reset, new customers and unseen products. The 100 reference predictions matched XGBoost exactly in the recorded run.

Run the optional browser checks and refresh both screenshots with:

```sh
python -m pip install playwright
python -m playwright install chromium
python browser_test.py
```
