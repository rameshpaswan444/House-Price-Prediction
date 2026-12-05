#Exploratory Data Analysis
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"

df = pd.read_csv(DATA_PATH)

print("===== PRICE STATISTICS =====")
print(df["Price"].describe())

print("\n===== AVERAGE PRICE BY LOCATION =====")
print(df.groupby("Location")["Price"].mean().sort_values(ascending=False))

print("\n===== AVERAGE PRICE BY BEDROOMS =====")
print(df.groupby("Bedrooms")["Price"].mean().sort_index())

print("\n===== AVERAGE PRICE BY BATHROOMS =====")
print(df.groupby("Bathrooms")["Price"].mean().sort_index())

print("\n===== AVERAGE PRICE BY AGE =====")
print(df.groupby("Age")["Price"].mean().sort_index())

print("\n===== CORRELATION MATRIX =====")
print(df[["Area", "Bedrooms", "Bathrooms", "Age", "Price"]].corr())