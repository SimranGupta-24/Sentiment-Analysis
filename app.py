from flask import Flask, render_template, request
import joblib

app = Flask(__name__, template_folder="templates", static_folder="static")

# Load saved model + vectorizer
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_sentiment(text):
    text_vec = vectorizer.transform([text])
    proba = model.predict_proba(text_vec)[0]
    pos = proba[1]

    if pos >= 0.65:
        return "good", "🙂 Good", pos
    elif pos <= 0.35:
        return "bad", "😡 Bad", pos
    else:
        return "neutral", "😐 Neutral", pos


@app.route("/", methods=["GET", "POST"])
def home():
    sentiment_class = None
    sentiment_label = ""
    score = None

    if request.method == "POST":
        user_text = request.form["review"]
        sentiment_class, sentiment_label, score = predict_sentiment(user_text)

    return render_template("index.html",
                           sentiment_class=sentiment_class,
                           sentiment_label=sentiment_label,
                           score=score)

if __name__ == "__main__":
    app.run(debug=False)
