
import os
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from mlflow.tracking import MlflowClient

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ==========================================
# 1. Project Configuration
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "tsunami.csv")

if not os.path.exists(DATA_PATH):
    DATA_PATH = os.path.join(BASE_DIR, "tsunami.csv.csv")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "Dataset not found. Expected tsunami.csv or tsunami.csv.csv"
    )

TARGET = "tsunami"

MODEL_DIR = os.path.join(BASE_DIR, "models")
ARTIFACT_DIR = os.path.join(BASE_DIR, "artifacts")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)


# ==========================================
# 2. Load Dataset
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())


# ==========================================
# 3. Data Preparation
# ==========================================

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' not found. "
        f"Available columns: {list(df.columns)}"
    )

df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Numerical features
X = X.select_dtypes(include=["number"])

if X.shape[1] == 0:
    raise ValueError("No numerical features found.")

if y.nunique() != 2:
    raise ValueError("Binary classification is required.")

if not pd.api.types.is_numeric_dtype(y):
    raise ValueError(
        "Target must contain numerical labels 0 and 1."
    )

if set(y.unique()) != {0, 1}:
    raise ValueError(
        "Target labels must be 0 and 1."
    )

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)


# ==========================================
# 4. Define Models
# ==========================================

models = {

    "Logistic Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            class_weight="balanced"
        ))
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42
        ))
    ])
}


# ==========================================
# 5. MLflow Configuration
# ==========================================

mlflow_db = os.path.join(BASE_DIR, "mlflow.db")

mlflow.set_tracking_uri(
    "sqlite:///" + mlflow_db.replace("\\", "/")
)

mlflow.set_experiment("Tsunami Prediction")


# ==========================================
# 6. Model Training and Tracking
# ==========================================

results = []

best_f1 = -1
best_model = None
best_model_name = None

for model_name, model in models.items():

    print("\n" + "=" * 50)
    print("Training:", model_name)
    print("=" * 50)

    with mlflow.start_run(run_name=model_name):

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        y_pred = model.predict(X_test)

        # Evaluation
        accuracy = accuracy_score(y_test, y_pred)

        precision = precision_score(
            y_test, y_pred, zero_division=0
        )

        recall = recall_score(
            y_test, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_test, y_pred, zero_division=0
        )

        # Log parameters
        mlflow.log_params({
            "model_name": model_name,
            "test_size": 0.2,
            "random_state": 42,
            "features_count": X_train.shape[1],
            "training_samples": len(X_train),
            "testing_samples": len(X_test)
        })

        # Log metrics
        mlflow.log_metrics({
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1
        })

        # Log model using pickle
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            serialization_format="pickle"
        )

        # Classification Report
        report = classification_report(
            y_test,
            y_pred,
            zero_division=0
        )

        report_path = os.path.join(
            ARTIFACT_DIR,
            f"{model_name.replace(' ', '_')}_report.txt"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            file.write(report)

        mlflow.log_artifact(report_path)

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))

        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues"
        )

        plt.title(f"{model_name} - Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        plt.tight_layout()

        cm_path = os.path.join(
            ARTIFACT_DIR,
            f"{model_name.replace(' ', '_')}_confusion_matrix.png"
        )

        plt.savefig(cm_path)
        plt.close()

        mlflow.log_artifact(cm_path)

        # Store results
        results.append({
            "Model": model_name,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1
        })

        print("Accuracy:", accuracy)
        print("Precision:", precision)
        print("Recall:", recall)
        print("F1 Score:", f1)

        # Select best model
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = model_name


# ==========================================
# 7. Compare Models
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nModel Comparison:")
print(results_df)

results_path = os.path.join(
    ARTIFACT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(results_path, index=False)


# ==========================================
# 8. Log Comparison to MLflow
# ==========================================

with mlflow.start_run(run_name="Model Comparison"):

    mlflow.log_artifact(results_path)

    mlflow.log_param(
        "best_model",
        best_model_name
    )

    mlflow.log_metric(
        "best_f1_score",
        best_f1
    )


# ==========================================
# 9. Save Best Model
# ==========================================


# ==========================================
# 9. Save Best Model
# ==========================================

best_model_path = os.path.join(
    MODEL_DIR,
    "tsunami_model.pkl"
)

joblib.dump(best_model, best_model_path)

print("\n" + "=" * 50)
print("FINAL RESULTS")
print("=" * 50)

print("Best Model:", best_model_name)
print("Best F1 Score:", best_f1)
print("Model saved at:", best_model_path)


# ==========================================
# 10. MLflow Model Registry
# ==========================================

from mlflow.tracking import MlflowClient

REGISTERED_MODEL_NAME = "TsunamiClassifier"

print("\nRegistering Best Model...")

with mlflow.start_run(run_name="Best Model Registration"):

    mlflow.log_param("best_model_name", best_model_name)
    mlflow.log_metric("best_f1_score", best_f1)

    model_info = mlflow.sklearn.log_model(
        sk_model=best_model,
        name="best_model",
        serialization_format="pickle",
        registered_model_name=REGISTERED_MODEL_NAME
    )

    print("Model URI:", model_info.model_uri)


# ==========================================
# 11. Verify Model Registration
# ==========================================

client = MlflowClient()

versions = client.search_model_versions(
    f"name='{REGISTERED_MODEL_NAME}'"
)

if versions:

    latest_version = max(
        versions,
        key=lambda v: int(v.version)
    )

    print("\nModel Registered Successfully!")
    print("Model Name:", REGISTERED_MODEL_NAME)
    print("Model Version:", latest_version.version)
    print("Model Status:", latest_version.status)

else:
    print("\nModel registration could not be verified.")


print("\nTraining and Registration Completed Successfully!")

