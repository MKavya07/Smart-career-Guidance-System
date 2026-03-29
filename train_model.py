import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset" / "Student Profiles.csv"
MODEL_DIR = BASE_DIR / "model"

TARGET_COLUMN = "Career"
RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURE_COLUMNS = [
    "SSC",
    "Inter",
    "Degree",
    "Math",
    "Logical",
    "Verbal",
    "Programming",
    "ProblemSolving",
    "Communication",
    "Leadership",
    "Creativity",
    "TechInterest",
    "ManagementInterest",
    "ResearchInterest",
    "CreativeInterest",
    "GovtInterest",
    "Analytical",
    "Learning",
    "Stress",
]


def ensure_directories():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)

    missing_columns = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


def preprocess_data(df):
    df = df.copy()

    if df[FEATURE_COLUMNS + [TARGET_COLUMN]].isnull().sum().sum() > 0:
        df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].fillna(df[FEATURE_COLUMNS].median())
        df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(df[TARGET_COLUMN].mode()[0])

    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, y, y_encoded, scaler, label_encoder


def train_models(X_train, y_train):
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
    }

    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

    return trained_models


def evaluate_models(models, X_train, X_test, y_train, y_test):
    results = {}

    for name, model in models.items():
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        results[name] = {
            "train_accuracy": round(accuracy_score(y_train, y_train_pred) * 100, 2),
            "test_accuracy": round(accuracy_score(y_test, y_test_pred) * 100, 2),
            "precision_weighted": round(
                precision_score(y_test, y_test_pred, average="weighted", zero_division=0) * 100, 2
            ),
            "recall_weighted": round(
                recall_score(y_test, y_test_pred, average="weighted", zero_division=0) * 100, 2
            ),
            "f1_weighted": round(
                f1_score(y_test, y_test_pred, average="weighted", zero_division=0) * 100, 2
            ),
        }

    return results


def run_cross_validation(model, X_scaled, y_encoded):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(model, X_scaled, y_encoded, cv=cv, scoring="accuracy", n_jobs=-1)
    return round(scores.mean() * 100, 2), round(scores.std() * 100, 2)


def save_artifacts(model, scaler, label_encoder, feature_columns, metrics_data):
    joblib.dump(model, MODEL_DIR / "career_model.pkl")
    joblib.dump(scaler, MODEL_DIR / "scaler.pkl")
    joblib.dump(label_encoder, MODEL_DIR / "label_encoder.pkl")
    joblib.dump(feature_columns, MODEL_DIR / "feature_names.pkl")

    with open(MODEL_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics_data, file, indent=4)


def plot_confusion_matrix(model, X_test, y_test, class_names):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(10, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "confusion_matrix.png", dpi=300)
    plt.close()


def plot_feature_importance(model, feature_columns):
    if not hasattr(model, "feature_importances_"):
        return

    importance_df = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    plt.figure(figsize=(12, 7))
    sns.barplot(data=importance_df, x="Importance", y="Feature", palette="viridis")
    plt.title("Feature Importance - Random Forest")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(MODEL_DIR / "feature_importance.png", dpi=300)
    plt.close()


def print_summary(df, y, label_encoder, evaluation_results, best_model_name, cv_mean, cv_std):
    print("\n" + "=" * 70)
    print("SMART CAREER GUIDANCE SYSTEM - MODEL TRAINING")
    print("=" * 70)

    print(f"\nDataset loaded successfully: {len(df)} records")
    print(f"Number of input features: {len(FEATURE_COLUMNS)}")
    print(f"Number of career classes: {len(label_encoder.classes_)}")

    print("\nCareer Classes:")
    for index, class_name in enumerate(label_encoder.classes_, start=1):
        print(f"{index}. {class_name}")

    print("\nClass Distribution:")
    print(y.value_counts().to_string())

    print("\nModel Comparison:")
    for name, metrics in evaluation_results.items():
        print(f"\n{name}")
        print(f"  Train Accuracy : {metrics['train_accuracy']}%")
        print(f"  Test Accuracy  : {metrics['test_accuracy']}%")
        print(f"  Precision      : {metrics['precision_weighted']}%")
        print(f"  Recall         : {metrics['recall_weighted']}%")
        print(f"  F1-Score       : {metrics['f1_weighted']}%")

    print(f"\nSelected Model: {best_model_name}")
    print(f"5-Fold CV Accuracy: {cv_mean}% (+/- {cv_std}%)")

    print("\nSaved Files:")
    print(f"- {MODEL_DIR / 'career_model.pkl'}")
    print(f"- {MODEL_DIR / 'scaler.pkl'}")
    print(f"- {MODEL_DIR / 'label_encoder.pkl'}")
    print(f"- {MODEL_DIR / 'feature_names.pkl'}")
    print(f"- {MODEL_DIR / 'metrics.json'}")
    print(f"- {MODEL_DIR / 'confusion_matrix.png'}")
    print(f"- {MODEL_DIR / 'feature_importance.png'}")

    print("\nTraining completed successfully.")
    print("=" * 70)


def main():
    ensure_directories()

    df = load_dataset()
    X, X_scaled, y, y_encoded, scaler, label_encoder = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y_encoded,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )

    trained_models = train_models(X_train, y_train)
    evaluation_results = evaluate_models(trained_models, X_train, X_test, y_train, y_test)

    best_model_name = max(
        evaluation_results,
        key=lambda name: evaluation_results[name]["test_accuracy"]
    )
    best_model = trained_models[best_model_name]

    cv_mean, cv_std = run_cross_validation(
        RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_split=4,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        X_scaled,
        y_encoded
    )

    y_test_pred = best_model.predict(X_test)
    report = classification_report(
        y_test,
        y_test_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    metrics_data = {
        "dataset_records": len(df),
        "feature_count": len(FEATURE_COLUMNS),
        "career_classes": label_encoder.classes_.tolist(),
        "selected_model": best_model_name,
        "model_comparison": evaluation_results,
        "cross_validation_accuracy_mean": cv_mean,
        "cross_validation_accuracy_std": cv_std,
        "classification_report": report,
    }

    save_artifacts(best_model, scaler, label_encoder, FEATURE_COLUMNS, metrics_data)
    plot_confusion_matrix(best_model, X_test, y_test, label_encoder.classes_)

    if hasattr(best_model, "feature_importances_"):
        plot_feature_importance(best_model, FEATURE_COLUMNS)
    else:
        random_forest_model = trained_models["Random Forest"]
        plot_feature_importance(random_forest_model, FEATURE_COLUMNS)

    print_summary(
        df=df,
        y=y,
        label_encoder=label_encoder,
        evaluation_results=evaluation_results,
        best_model_name=best_model_name,
        cv_mean=cv_mean,
        cv_std=cv_std
    )


if __name__ == "__main__":
    main()