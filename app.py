from flask import Flask, render_template, request, redirect, url_for, session
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)
app.secret_key = "blood_cancer_secret_key"

# Load model
model = tf.keras.models.load_model("blood_cancer_model.h5")

@app.route("/", methods=["GET"])
def home():
    result = session.pop("result", None)
    confidence = session.pop("confidence", None)
    file_path = session.pop("file_path", None)

    return render_template(
        "index.html",
        result=result,
        confidence=confidence,
        file_path=file_path
    )

@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("file")

    if not file:
        return redirect(url_for("home"))

    file_path = os.path.join("static", file.filename)
    file.save(file_path)

    img = image.load_img(file_path, target_size=(64, 64))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)[0][0]
    result = "ALL - Cancerous" if prediction > 0.5 else "HEM - Healthy"
    confidence = round(prediction * 100 if prediction > 0.5 else (1 - prediction) * 100, 2)

    session["result"] = result
    session["confidence"] = confidence
    session["file_path"] = file_path

    # 🔴 THIS REDIRECT IS THE KEY
    return redirect(url_for("home"))

if __name__ == "__main__":
    app.run(debug=True)
