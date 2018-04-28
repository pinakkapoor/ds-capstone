# ds-capstone

senior capstone project for DS 390 at UMass. predicting airbnb listing prices in boston using listing features, host characteristics, and neighborhood data.

dataset: [Inside Airbnb](http://insideairbnb.com/get-the-data.html) — Boston listings snapshot

## results

best model: gradient boosted trees (XGBoost)
- R² = 0.72 on held-out test set
- RMSE = $48.30
- top features: room type, neighborhood, accommodates, reviews, availability

random forest was close (R² = 0.70) but XGBoost handled the interaction effects between neighborhood and room type better.

linear regression baseline was R² = 0.52 which is honestly not bad for how messy this data is.

## structure

```
notebooks/
  01_exploration.py      # EDA and data cleaning
  02_feature_eng.py      # feature engineering
  03_modeling.py          # model training and evaluation
src/
  features.py            # feature engineering functions
  evaluate.py            # model evaluation utilities
data/
  README.md              # instructions for getting the dataset
```

## setup

```
pip install -r requirements.txt
```

download the boston listings.csv from Inside Airbnb and put it in `data/`.

## what i learned

- feature engineering matters way more than model selection. adding neighborhood price percentiles and "superhost x room type" interactions improved R² by 0.08
- airbnb pricing is honestly pretty efficient — hard to find listings that are obviously mispriced once you control for location and room type
- text features from listing descriptions didn't help as much as i expected. turns out "cozy" doesn't mean cheap

