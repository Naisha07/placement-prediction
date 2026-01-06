from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model and accuracy data
model = pickle.load(open("placement_model.pkl", "rb"))
accuracies = pickle.load(open("model_accuracies.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html", accuracies=accuracies)

@app.route("/predict", methods=["POST"])
def predict():
    features = [
        float(request.form["StudentID"]),
        float(request.form["CGPA"]),
        float(request.form["Internships"]),
        float(request.form["Projects"]),
        float(request.form["Workshops"]),
        float(request.form["Aptitude"]),
        float(request.form["SoftSkills"]),
        float(request.form["Extra"]),
        float(request.form["Training"]),
        float(request.form["SSC"]),
        float(request.form["HSC"])
    ]

    prediction = model.predict([features])[0]
    result = "Placed ✅" if prediction == 1 else "Not Placed ❌"

    return render_template(
        "index.html",
        prediction_text=result,
        accuracies=accuracies
    )

if __name__ == "__main__":
    app.run(debug=True)
