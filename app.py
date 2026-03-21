from flask import Flask, request, jsonify, render_template, send_from_directory
import os
import traceback

from model.train import DiabetesModel

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)

# ── Auto-detect dataset (csv or xlsx) ──────────────────────────────────────
def _find_dataset():
    base = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        "Dataset of Diabetes .xlsx",
        "Dataset of Diabetes.xlsx",
        "Dataset of Diabetes .xls",
        "Dataset of Diabetes.xls",
        "Dataset of Diabetes .csv",
        "Dataset of Diabetes.csv",
    ]
    for name in candidates:
        path = os.path.join(base, name)
        if os.path.exists(path):
            print(f"[app] Found dataset: {name}")
            return path
    raise FileNotFoundError(
        "\n\nDataset not found! Place your Excel file in the project root folder.\n"
        f"Looking in: {base}\n"
        "Expected filename: 'Dataset of Diabetes .xlsx' or 'Dataset of Diabetes.xlsx'"
    )

DATASET_PATH = _find_dataset()
model_handler = DiabetesModel(DATASET_PATH)
model_handler.load_and_train()

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        result = model_handler.predict_and_visualize(data)
        return jsonify(result)
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/dataset-stats", methods=["GET"])
def dataset_stats():
    try:
        stats = model_handler.get_dataset_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/static/graphs/<path:filename>")
def serve_graph(filename):
    graphs_dir = os.path.join(app.root_path, "static", "graphs")
    return send_from_directory(graphs_dir, filename)

if __name__ == "__main__":
    app.run(debug=True, port=5000)