from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "house_data.csv"

df = pd.read_csv(DATA_PATH)


# 1. Area vs Price
plt.figure(figsize=(8, 5))
plt.scatter(df["Area"], df["Price"])
plt.xlabel("Area")
plt.ylabel("Price")
plt.title("Area vs Price")
plt.show()


# 2. Age vs Price
plt.figure(figsize=(8, 5))
plt.scatter(df["Age"], df["Price"])
plt.xlabel("Age")
plt.ylabel("Price")
plt.title("Age vs Price")
plt.show()


# 3. Price by Location
df.groupby("Location")["Price"].mean().plot(kind="bar")

plt.xlabel("Location")
plt.ylabel("Average Price")
plt.title("Average Price by Location")
plt.xticks(rotation=0)
plt.show()


# 4. Correlation Heatmap
correlation = df[
    ["Area", "Bedrooms", "Bathrooms", "Age", "Price"]
].corr()

plt.figure(figsize=(8, 6))
plt.imshow(correlation, interpolation="none")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.colorbar()

plt.title("Correlation Heatmap")
plt.show()