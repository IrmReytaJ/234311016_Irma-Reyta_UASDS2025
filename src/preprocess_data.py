import os
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

RAW_PATH = "../data/raw/in-vehicle-coupon-recommendation.csv"
PROCESSED_PATH = "../data/processed/coupon_processed.csv"

os.makedirs("../data/processed", exist_ok=True)

# Load data
df = pd.read_csv(RAW_PATH)

# Target
y = df["Y"]
X = df.drop(columns=["Y"])

# Pisahkan kolom
cat_cols = X.select_dtypes(include="object").columns
num_cols = X.select_dtypes(exclude="object").columns

# Transformer
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", "passthrough", num_cols)
    ]
)

# Transform
X_processed = preprocessor.fit_transform(X)

# Convert ke DataFrame
feature_names = (
    preprocessor.named_transformers_["cat"]
    .get_feature_names_out(cat_cols)
    .tolist() + num_cols.tolist()
)

df_processed = pd.DataFrame(X_processed.toarray(), columns=feature_names)
df_processed["Y"] = y.values

# Save
df_processed.to_csv(PROCESSED_PATH, index=False)
print("Data preprocessing selesai")
