from flask import Flask, request, jsonify, render_template
from logo_pipeline import predict_image
import os

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"result": "No file uploaded!"})
    
    file = request.files["file"]
    file_path = f"temp_{file.filename}"
    file.save(file_path)

    try:
        label, score = predict_image(file_path, return_score=True)
        os.remove(file_path)
        return jsonify({"result": f"{label}  (score={score:.3f})"})
    except Exception as e:
        os.remove(file_path)
        return jsonify({"result": f"Error: {str(e)}"})

if __name__ == "__main__":
    app.run(debug=True)
