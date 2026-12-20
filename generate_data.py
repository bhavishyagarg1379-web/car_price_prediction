"""
generate_data.py
Generates a synthetic car price dataset for training.
"""

import numpy as np
import pandas as pd

# Reproducibility
np.random.seed(42)
n = 1500

# Categorical choices
brands = ["Toyota", "Honda", "Ford", "BMW", "Mercedes", "Audi", "Hyundai", "Kia", "Tesla", "Nissan"]
fuel_types = ["Petrol", "Diesel", "Electric", "Hybrid"]
transmissions = ["Manual", "Automatic"]
owners = [1, 2, 3]

brands_arr = np.random.choice(brands, n)
fuel_arr = np.random.choice(fuel_types, n, p=[0.45, 0.25, 0.10, 0.20])
trans_arr = np.random.choice(transmissions, n, p=[0.4, 0.6])
owner_arr = np.random.choice(owners, n, p=[0.6, 0.3, 0.1])

year = np.random.randint(2010, 2024, n)
km_driven = np.random.randint(500, 150000, n)
engine_cc = np.random.choice([1000, 1200, 1500, 1800, 2000, 2500, 3000], n)
seats = np.random.choice([4, 5, 6, 7], n, p=[0.2, 0.6, 0.1, 0.1])
mileage = np.round(np.random.uniform(8, 30, n), 1)

# Brand multipliers (luxury brands cost more)
brand_multiplier = {
    "Toyota": 1.0, "Honda": 1.0, "Ford": 1.05, "BMW": 1.8,
    "Mercedes": 1.9, "Audi": 1.7, "Hyundai": 0.85, "Kia": 0.85,
    "Tesla": 2.0, "Nissan": 0.95,
}
fuel_multiplier = {"Petrol": 1.0, "Diesel": 1.1, "Electric": 1.5, "Hybrid": 1.25}
trans_multiplier = {"Manual": 1.0, "Automatic": 1.15}

# Base price calculation
base_price = 500_000  # in INR (base for 2010 car)
age = 2024 - year

price = (
    base_price
    + (year - 2010) * 45_000            # newer = pricier
    - age * 20_000                       # depreciation
    - (km_driven / 1000) * 1_500         # usage depreciation
    + engine_cc * 60                     # engine size
    + mileage * 2_000                    # fuel efficiency
    + seats * 10_000
)

price *= np.array([brand_multiplier[b] for b in brands_arr])
price *= np.array([fuel_multiplier[f] for f in fuel_arr])
price *= np.array([trans_multiplier[t] for t in trans_arr])
price -= (owner_arr - 1) * 30_000        # more owners = cheaper

# Add noise
price += np.random.normal(0, 40_000, n)
price = np.clip(price, 100_000, None)
price = np.round(price, -3)              # round to nearest 1000

df = pd.DataFrame({
    "brand": brands_arr,
    "year": year,
    "km_driven": km_driven,
    "fuel_type": fuel_arr,
    "transmission": trans_arr,
    "owner": owner_arr,
    "engine_cc": engine_cc,
    "seats": seats,
    "mileage": mileage,
    "price": price.astype(int),
})

df.to_csv("car_data.csv", index=False)
print(f"✅ Generated {len(df)} rows -> car_data.csv")
print(df.head())
print("\nPrice stats:\n", df["price"].describe())