from pathlib import Path
import sys

from flask import Flask, request, jsonify
from flask_cors import CORS

# ----------------------------------------------------------
# Résolution des imports du projet
# ----------------------------------------------------------
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
SRC_DIR = PROJECT_ROOT / "src"

for p in [str(PROJECT_ROOT), str(SRC_DIR)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from predict import predict_one, predict_from_dataframe


# ----------------------------------------------------------
# App Flask
# ----------------------------------------------------------
app = Flask(__name__)

# Mets ici les URLs de ton front
ALLOWED_ORIGINS = [
    "http://localhost:5173",   # Vite
    "http://127.0.0.1:5173",
    "http://localhost:3000",   # React éventuel
    "http://127.0.0.1:3000",
]

CORS(
    app,
    resources={r"/api/*": {"origins": ALLOWED_ORIGINS}},
    supports_credentials=True
)


# ----------------------------------------------------------
# Routes
# ----------------------------------------------------------
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "API Flask opérationnelle"
    }), 200


@app.route("/api/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if data is None:
            return jsonify({
                "success": False,
                "error": "Aucune donnée JSON reçue."
            }), 400

        # Cas 1 : une seule ligne
        if isinstance(data, dict):
            result = predict_one(data)
            return jsonify({
                "success": True,
                "prediction": result
            }), 200

        # Cas 2 : plusieurs lignes
        if isinstance(data, list):
            result_df = predict_from_dataframe(data)
            return jsonify({
                "success": True,
                "predictions": result_df.to_dict(orient="records")
            }), 200

        return jsonify({
            "success": False,
            "error": "Le format des données doit être un objet JSON ou une liste d'objets JSON."
        }), 400

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


# ----------------------------------------------------------
# Lancement local
# ----------------------------------------------------------
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)