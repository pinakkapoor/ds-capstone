"""
01 - Exploratory Data Analysis
DS 390 Capstone — Airbnb Price Prediction

just getting a feel for the data before doing anything fancy
"""

import sys
sys.path.insert(0, '..')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from src.features import load_and_clean


def main():
    df = load_and_clean('data/listings.csv')

    print('\n=== Basic Stats ===')
    print(f'listings: {len(df)}')
    print(f'neighborhoods: {df["neighbourhood_cleansed"].nunique()}')
    print(f'price range: ${df["price"].min():.0f} - ${df["price"].max():.0f}')
    print(f'median price: ${df["price"].median():.0f}')
    print(f'mean price: ${df["price"].mean():.0f}')

    print('\n=== Room Type Distribution ===')
    print(df['room_type'].value_counts())

    print('\n=== Top 10 Neighborhoods by Median Price ===')
    nbhd_prices = df.groupby('neighbourhood_cleansed')['price'].median().sort_values(ascending=False)
    print(nbhd_prices.head(10))

    # price distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.hist(df['price'], bins=50, color='#1976d2', alpha=0.7, edgecolor='white')
    ax1.set_xlabel('Price ($)')
    ax1.set_ylabel('Count')
    ax1.set_title('Price Distribution')
    ax1.axvline(df['price'].median(), color='red', linestyle='--', label=f'median: ${df["price"].median():.0f}')
    ax1.legend()

    ax2.hist(np.log1p(df['price']), bins=50, color='#388e3c', alpha=0.7, edgecolor='white')
    ax2.set_xlabel('log(Price)')
    ax2.set_ylabel('Count')
    ax2.set_title('Log Price Distribution (much more normal)')

    plt.tight_layout()
    plt.savefig('price_distribution.png', dpi=150)
    print('\nsaved price_distribution.png')

    # price by room type
    fig, ax = plt.subplots(figsize=(10, 6))
    df.boxplot(column='price', by='room_type', ax=ax)
    ax.set_title('Price by Room Type')
    ax.set_ylabel('Price ($)')
    ax.set_ylim(0, 500)
    plt.suptitle('')
    plt.tight_layout()
    plt.savefig('price_by_room_type.png', dpi=150)

    # correlation matrix for numeric features
    numeric_cols = ['price', 'accommodates', 'bedrooms', 'bathrooms', 'beds',
                    'number_of_reviews', 'reviews_per_month', 'availability_365']
    corr = df[numeric_cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax)
    ax.set_title('Feature Correlations')
    plt.tight_layout()
    plt.savefig('correlations.png', dpi=150)
    print('saved correlations.png')

    # null analysis
    print('\n=== Missing Values (top 10) ===')
    nulls = df.isnull().sum().sort_values(ascending=False)
    print(nulls[nulls > 0].head(10))


if __name__ == '__main__':
    main()
