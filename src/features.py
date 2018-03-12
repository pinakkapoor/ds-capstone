"""
feature engineering for airbnb price prediction
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def load_and_clean(filepath):
    """load raw listings.csv and do basic cleaning"""
    df = pd.read_csv(filepath)

    # price is a string like "$150.00" — fix it
    df['price'] = df['price'].str.replace('$', '').str.replace(',', '').astype(float)

    # drop listings with no price or price = 0
    df = df[df['price'] > 0]

    # drop extreme outliers (> $1000/night probably not typical)
    df = df[df['price'] <= 1000]

    # fill some obvious nulls
    df['reviews_per_month'] = df['reviews_per_month'].fillna(0)
    df['host_is_superhost'] = df['host_is_superhost'].map({'t': 1, 'f': 0}).fillna(0)
    df['instant_bookable'] = df['instant_bookable'].map({'t': 1, 'f': 0}).fillna(0)

    print(f'loaded {len(df)} listings after cleaning')
    return df


def build_features(df):
    """
    create feature matrix for modeling
    """
    features = pd.DataFrame(index=df.index)

    # numeric features
    num_cols = [
        'accommodates', 'bedrooms', 'bathrooms', 'beds',
        'minimum_nights', 'maximum_nights',
        'number_of_reviews', 'reviews_per_month',
        'calculated_host_listings_count',
        'availability_365',
    ]
    for col in num_cols:
        if col in df.columns:
            features[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)

    # binary features
    features['is_superhost'] = df['host_is_superhost'].astype(int)
    features['instant_bookable'] = df['instant_bookable'].astype(int)

    # room type encoding
    room_dummies = pd.get_dummies(df['room_type'], prefix='room')
    features = pd.concat([features, room_dummies], axis=1)

    # neighborhood
    if 'neighbourhood_cleansed' in df.columns:
        nbhd_dummies = pd.get_dummies(df['neighbourhood_cleansed'], prefix='nbhd')
        features = pd.concat([features, nbhd_dummies], axis=1)

    # derived features
    features['reviews_to_availability'] = (
        features['number_of_reviews'] / (features['availability_365'] + 1)
    )
    features['beds_per_person'] = features['beds'] / (features['accommodates'] + 1)

    # neighborhood price features (this was the big improvement)
    if 'neighbourhood_cleansed' in df.columns:
        nbhd_stats = df.groupby('neighbourhood_cleansed')['price'].agg(['median', 'mean', 'std'])
        nbhd_stats.columns = ['nbhd_median_price', 'nbhd_mean_price', 'nbhd_std_price']
        nbhd_map = df['neighbourhood_cleansed'].map(nbhd_stats['nbhd_median_price'])
        features['nbhd_median_price'] = nbhd_map.values

    # superhost x room type interaction
    if 'room_Entire home/apt' in features.columns:
        features['superhost_entire'] = features['is_superhost'] * features['room_Entire home/apt']

    # description length (weak feature but worth trying)
    if 'description' in df.columns:
        features['desc_length'] = df['description'].fillna('').str.len()

    # host tenure
    if 'host_since' in df.columns:
        host_since = pd.to_datetime(df['host_since'], errors='coerce')
        features['host_days'] = (pd.Timestamp('2017-12-01') - host_since).dt.days.fillna(0)

    features = features.fillna(0)
    print(f'built {features.shape[1]} features')
    return features


def get_target(df):
    """log-transform price for better model fit"""
    return np.log1p(df['price'])
