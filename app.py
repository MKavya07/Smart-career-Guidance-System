from pathlib import Path
import os
import json
from datetime import datetime
from functools import wraps
import numpy as np
import joblib
import mysql.connector
from flask import Flask, render_template, request, jsonify, send_from_directory, abort, redirect, url_for, session
from werkzeug.security import check_password_hash

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "smart-career-dev-secret-change-me")

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DB_CONFIG = {
    "host": os.getenv("MYSQL_HOST", "localhost"),
    "port": int(os.getenv("MYSQL_PORT", "3306")),
    "user": os.getenv("MYSQL_USER", "career_app"),
    "password": os.getenv("MYSQL_PASSWORD", "Career@123"),
    "database": os.getenv("MYSQL_DATABASE", "smart_career_db")
}
GRAPH_FILES = {
    "confusion_matrix": "confusion_matrix.png",
    "feature_importance": "feature_importance.png"
}

CAREER_DESCRIPTIONS = {
    "Software Engineer": "Builds and maintains software applications and systems.",
    "Data Scientist": "Uses data analysis and machine learning to generate insights.",
    "System Analyst": "Analyzes requirements and designs technical system solutions.",
    "HR": "Handles recruitment, employee relations, and people management.",
    "Manager": "Leads teams, planning, execution, and decision-making.",
    "Researcher": "Focuses on advanced studies, experiments, and innovation.",
    "Graphic Designer": "Creates visual communication, branding, and design assets.",
    "Government Officer": "Works in public administration and government services."
}


def load_artifacts():
    model = joblib.load(MODEL_DIR / "career_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    label_encoder = joblib.load(MODEL_DIR / "label_encoder.pkl")
    feature_names = joblib.load(MODEL_DIR / "feature_names.pkl")
    return model, scaler, label_encoder, feature_names


MODEL, SCALER, LABEL_ENCODER, FEATURE_NAMES = load_artifacts()


def get_graph_availability():
    return {
        key: (MODEL_DIR / filename).exists()
        for key, filename in GRAPH_FILES.items()
    }


def get_db_connection():
    return mysql.connector.connect(**DB_CONFIG)


def log_prediction(input_payload, recommendations):
    """Persist a prediction row to MySQL."""
    if not recommendations:
        return

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO predictions
            (predicted_at, input_features, top_career, top_confidence, all_results)
            VALUES (%s, %s, %s, %s, %s)
            """,
            (
                datetime.now(),
                json.dumps(input_payload),
                recommendations[0]["career"],
                float(recommendations[0]["confidence"]),
                json.dumps(recommendations),
            ),
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def verify_user(username, password):
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    try:
        cursor.execute(
            "SELECT username, password_hash FROM users WHERE username = %s LIMIT 1",
            (username,)
        )
        row = cursor.fetchone()
    finally:
        cursor.close()
        conn.close()

    if not row:
        return False

    stored = row["password_hash"]
    # Accept both hashed and plain-text values for compatibility with simple demo data.
    return check_password_hash(stored, password) or stored == password


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped


def parse_input(data_dict):
    values = []
    for feature in FEATURE_NAMES:
        if feature not in data_dict:
            raise ValueError(f"Missing field: {feature}")
        values.append(float(data_dict[feature]))
    return np.array(values, dtype=float).reshape(1, -1)


def get_top3(features):
    scaled = SCALER.transform(features)
    probs = MODEL.predict_proba(scaled)[0]
    top_idx = np.argsort(probs)[::-1][:3]

    recommendations = []
    for rank, idx in enumerate(top_idx, start=1):
        career = LABEL_ENCODER.inverse_transform([idx])[0]
        confidence = round(float(probs[idx]) * 100, 2)
        recommendations.append({
            "rank": rank,
            "career": career,
            "confidence": confidence,
            "description": CAREER_DESCRIPTIONS.get(career, "Recommended career path.")
        })

    return recommendations


def get_top_features(input_row, top_n=5):
    if not hasattr(MODEL, "feature_importances_"):
        return []

    pairs = list(zip(FEATURE_NAMES, MODEL.feature_importances_, input_row.flatten().tolist()))
    pairs.sort(key=lambda x: x[1], reverse=True)

    out = []
    for name, imp, val in pairs[:top_n]:
        out.append({
            "name": name,
            "importance": f"{imp * 100:.2f}%",
            "value": f"{val:.2f}"
        })
    return out


@app.route("/", methods=["GET"])
@login_required
def home():
    return render_template(
        "index.html",
        feature_names=FEATURE_NAMES,
        current_user=session.get("user")
    )


@app.route("/login", methods=["GET", "POST"])
def login():
    if "user" in session:
        return redirect(url_for("home"))

    if request.method == "GET":
        return render_template("login.html", error=None)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")

    if not username or not password:
        return render_template("login.html", error="Username and password are required."), 400

    try:
        if verify_user(username, password):
            session["user"] = username
            return redirect(url_for("home"))
        return render_template("login.html", error="Invalid username or password."), 401
    except mysql.connector.Error as exc:
        return render_template("login.html", error=f"Database connection failed: {exc}"), 500


@app.route("/logout", methods=["GET"])
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


@app.route("/predict", methods=["POST"])
@login_required
def predict():
    try:
        features = parse_input(request.form)
        recommendations = get_top3(features)
        top_features = get_top_features(features)
        log_prediction(dict(request.form), recommendations)
        graph_flags = get_graph_availability()
        return render_template(
            "result.html",
            recommendations=recommendations,
            top_features=top_features,
            graph_flags=graph_flags,
            current_user=session.get("user"),
            error=None
        )
    except Exception as exc:
        return render_template(
            "result.html",
            recommendations=[],
            top_features=[],
            graph_flags=get_graph_availability(),
            current_user=session.get("user"),
            error=str(exc)
        ), 400


@app.route("/model/graphs/<path:filename>", methods=["GET"])
@login_required
def model_graph(filename):
    if filename not in GRAPH_FILES.values():
        abort(404)
    return send_from_directory(MODEL_DIR, filename)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        features = parse_input(data)
        recommendations = get_top3(features)
        top_features = get_top_features(features)
        log_prediction(data, recommendations)

        return jsonify({
            "success": True,
            "data": {
                "recommendations": recommendations,
                "top_features": top_features
            }
        })
    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


if __name__ == "__main__":
    app.run(debug=True)
    