from flask import Flask, render_template, request
import joblib

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        text = request.form["news_text"]
        pred = model.predict([text])[0]

        if pred == 1:
            prediction = "Fake News"
        else:
            prediction = "Real News"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
