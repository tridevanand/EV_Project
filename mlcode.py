import pandas as pd
import re
from io import StringIO
import csv

# ============================================
# 🔋 EV Adoption Model — Fully Fixed for ev_dataset.csv
# ============================================

# Step 1: Read raw file
with open("ev_dataset.csv", "r") as f:
    raw = f.read().strip()

# Step 2: Insert newline before every date pattern (Month DD YYYY,)
# Use lookbehind to avoid matching inside numbers
cleaned = re.sub(r'([A-Z][a-z]+ \d{1,2} \d{4},)', r'\n\1', raw).strip()

# Step 3: Parse lines with csv reader (respects quotes)
records = []
for line in cleaned.splitlines():
    if not line:
        continue
    try:
        f = StringIO(line)
        reader = csv.reader(f, quotechar='"')
        for row in reader:
            if len(row) == 10:
                records.append(row)
            elif len(row) > 10:
                # Merge numeric fields if over-split
                row = row[:6] + [','.join(row[6:10])] + row[10:]
                if len(row) == 10:
                    records.append(row)
    except Exception as e:
        continue  # skip malformed lines

# Step 4: Create DataFrame
df = pd.DataFrame(records, columns=[
    "Date", "County", "State", "Vehicle_Type",
    "BEV", "PHEV", "Total_EVs", "Total_Vehicles",
    "Total_Vehicles_Cumulative", "EV_Percent"
])

print(f"✅ Parsed {len(df)} records.")

# Step 5: Clean numeric columns
def clean_num(x):
    if pd.isna(x) or x == '' or x == '""':
        return 0.0
    # Remove commas and quotes, extract leading number if needed
    x_clean = str(x).replace(",", "").replace('"', "").strip()
    # If it starts with a number (even if followed by text), extract it
    match = re.match(r"[\d.]+", x_clean)
    if match:
        return float(match.group())
    return 0.0

for col in ["BEV", "PHEV", "Total_EVs", "Total_Vehicles", "EV_Percent"]:
    df[col] = df[col].apply(clean_num)

# Step 6: Extract Year — ONLY from valid dates
df["Year"] = df["Date"].astype(str).str.extract(r'(\d{4})')
df = df.dropna(subset=["Year"])  # Remove rows with no year
df["Year"] = df["Year"].astype(int)

# Step 7: Keep only Passenger vehicles
df = df[df["Vehicle_Type"] == "Passenger"].copy()

# Safety check
if df.empty:
    raise ValueError("No valid Passenger records found after cleaning!")

# Step 8: Prepare features
df_final = df[["Year", "State", "Total_Vehicles", "EV_Percent", "Total_EVs"]].copy()
df_encoded = pd.get_dummies(df_final, columns=["State"], drop_first=True)

X = df_encoded.drop(columns=["Total_EVs"])
y = df_encoded["Total_EVs"]

print(f"✅ Final dataset: {X.shape[0]} rows, {X.shape[1]} features")

# Step 9: Train model
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# Evaluate
r2 = r2_score(y_test, model.predict(X_test))
mae = mean_absolute_error(y_test, model.predict(X_test))

print(f"\n🎯 Model Performance:")
print(f"R²: {r2:.4f}")
print(f"MAE: {mae:.2f}")