"""
Generates the CSV datasets used by the from-scratch ML notebooks.
Run once: python generate_datasets.py
Uses a fixed random seed so results are reproducible.
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)


def generate_house_prices(n=120):
    """Synthetic house-price dataset for the Linear Regression notebook."""
    area = RNG.integers(500, 4000, n)                     # sq. ft.
    bedrooms = RNG.integers(1, 6, n)                       # count
    age = RNG.integers(0, 40, n)                           # years since built

    noise = RNG.normal(0, 15000, n)
    price = (
        60 * area
        + 12000 * bedrooms
        - 800 * age
        + 25000
        + noise
    )
    price = np.round(price, -2).clip(min=20000)

    df = pd.DataFrame({
        "Area_sqft": area,
        "Bedrooms": bedrooms,
        "Age_years": age,
        "Price": price.astype(int),
    })
    df.to_csv("house_prices.csv", index=False)
    print("Wrote house_prices.csv:", df.shape)


def generate_customer_segmentation(n=160):
    """Synthetic mall-customer style dataset for the K-Means notebook."""
    cluster_centers = [
        (25, 25),   # young, low income & low spending
        (30, 85),   # young, low income but high spending (impulsive)
        (55, 30),   # older, high income, low spending (savers)
        (45, 80),   # older, high income, high spending
        (35, 55),   # mid income, mid spending
    ]
    per_cluster = n // len(cluster_centers)

    rows = []
    for income_c, spend_c in cluster_centers:
        income = RNG.normal(income_c, 6, per_cluster).clip(10, 140)
        spend = RNG.normal(spend_c, 8, per_cluster).clip(1, 100)
        rows.append(np.column_stack([income, spend]))

    data = np.vstack(rows)
    RNG.shuffle(data)

    df = pd.DataFrame({
        "CustomerID": np.arange(1, len(data) + 1),
        "Annual_Income_k": np.round(data[:, 0], 1),
        "Spending_Score": np.round(data[:, 1], 1),
    })
    df.to_csv("customer_segmentation.csv", index=False)
    print("Wrote customer_segmentation.csv:", df.shape)


if __name__ == "__main__":
    generate_house_prices()
    generate_customer_segmentation()
