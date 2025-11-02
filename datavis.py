# ============================================
# 📊 ELECTRIC VEHICLE DATA VISUALIZATION
# ============================================

# ---- Import Required Libraries ----
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---- Step 1: Load Dataset ----
df = pd.read_csv("ev_dataset.csv")

print("\n✅ Dataset Loaded Successfully!")
print(df.head())
print("\n📈 Column Names:", df.columns.tolist())

# ---- Step 2: Basic Info ----
print("\n📦 Dataset Info:")
print(df.describe())

# ---- Step 3: Data Visualization ----
print("\n📊 Generating Visualizations...")

# 1️⃣ EV Sales by Year and Country
if "EV_Sales" in df.columns and "Year" in df.columns and "Country" in df.columns:
    plt.figure(figsize=(7, 4))
    sns.barplot(x="Year", y="EV_Sales", hue="Country", data=df)
    plt.title("EV Sales by Year and Country")
    plt.tight_layout()
    plt.show()

# 2️⃣ Relationship: Charging Stations vs EV Sales
if "Charging_Stations" in df.columns and "EV_Sales" in df.columns:
    plt.figure(figsize=(6, 4))
    sns.scatterplot(
        x="Charging_Stations", y="EV_Sales", hue="Country", data=df, s=100
    )
    plt.title("Charging Stations vs EV Sales")
    plt.tight_layout()
    plt.show()

# 3️⃣ Correlation Heatmap (for numeric data)
plt.figure(figsize=(8, 5))
sns.heatmap(df.select_dtypes(include=["number"]).corr(), annot=True, cmap="Blues", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()

print("\n✅ Data Visualization Completed Successfully!")