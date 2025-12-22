import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

DATA_PATH = "../data/processed/coupon_processed.csv"
MODEL_PATH = "../models/mlp.pkl"

os.makedirs("../models", exist_ok=True)

df = pd.read_csv(DATA_PATH)

X = df.drop(columns=["Y"])
y = df["Y"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        max_iter=100,
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)
joblib.dump(pipeline, MODEL_PATH)

print("MLP trained & saved")
