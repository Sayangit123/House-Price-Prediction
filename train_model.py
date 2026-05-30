import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("data/house_data.csv")

# Feature engineering
data["Price_Per_Sqft"] = data["Price"] / data["Area"]
data["Total_Rooms"] = data["Bedrooms"] + data["Bathrooms"]

# Input and output
X = data[["Area", "Bedrooms", "Bathrooms", "Age", "Location", "Parking", "Total_Rooms"]]
y = data["Price"]

# Numerical and categorical columns
numeric_features = ["Area", "Bedrooms", "Bathrooms", "Age", "Parking", "Total_Rooms"]
categorical_features = ["Location"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42)
}

best_model = None
best_score = -1
best_model_name = ""

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    print(f"\n{name}")
    print("Mean Absolute Error:", round(mae, 2))
    print("R2 Score:", round(r2, 2))

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_model_name = name

# Save best model
joblib.dump(best_model, "models/house_model.pkl")

print("\nBest Model Saved:", best_model_name)