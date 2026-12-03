from flask import Flask, render_template, request
import joblib
import os
import csv
from datetime import datetime
from urllib.parse import urlparse

app = Flask(__name__)

# Load ML model with error handling
MODEL_PATH = "model.pkl"

def load_model():
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file '{MODEL_PATH}' not found. Please run train_model.py first.")

        model = joblib.load(MODEL_PATH)
        print("  Model loaded successfully!")
        return model
    except Exception as e:
        print(f" Error loading model: {e}")
        return None

model = load_model()

# Trusted sites
TRUSTED_SITES = [
    "bbc.com",
    "cnn.com",
    "reuters.com",
    "ndtv.com",
    "timesofindia.indiatimes.com",
    "thehindu.com",
    "indianexpress.com"
]

@app.route("/")
def home():
    return render_template("index.html", model_loaded=model is not None)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("index.html", error="Model not loaded. Please train the model first.")

    news_text = request.form.get("news", "").strip()
    news_url = request.form.get("url", "").strip()

    # Check if both fields are empty
    if not news_text and not news_url:
        return render_template("index.html", error="Please enter either news text or a URL!")

    result_type = "text" if news_text else "url"
    input_content = news_text if news_text else news_url

    try:
        if news_text:  # Text analysis using ML model
            prediction = model.predict([news_text])[0]

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba([news_text])[0]
                confidence = float(max(proba))
                confidence_percent = f"{confidence * 100:.1f}%"
            else:
                confidence_percent = "N/A"

        else:  # URL analysis using domain checking
            domain = urlparse(news_url).netloc.lower()

            # Check if domain is in trusted sites
            if any(trusted_site in domain for trusted_site in TRUSTED_SITES):
                prediction, confidence = "real", 90
            else:
                prediction, confidence = "fake", 60

            confidence_percent = f"{confidence * 100:.1f}%"

            # Save URL verification to file
            os.makedirs("links", exist_ok=True)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # Save to CSV
            with open("links/verified_links.csv", "a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if f.tell() == 0:  # Write header if file is empty
                    writer.writerow(["date", "url", "result", "confidence"])
                writer.writerow([timestamp, news_url, prediction, f"{confidence:.2f}"])

            # Save to TXT
            with open("links/verified_links.txt", "a", encoding="utf-8") as f:
                f.write(f"Date: {timestamp}\nURL: {news_url}\nResult: {prediction}\nConfidence: {confidence:.2%}\n")
                f.write("-" * 40 + "\n")

        return render_template("predict.html",
                            news=input_content,
                            result=prediction,
                            confidence=confidence_percent,
                            result_type=result_type)

    except Exception as e:
        return render_template("index.html", error=f"Prediction error: {str(e)}")

if __name__ == "__main__":
    print(" Starting Fake News Detection System...")
    if model is None:
        print("  WARNING: Model not loaded. System will not work properly.")
        print(" Run 'python train_model.py' first to train and save the model.")
    else:
        print(" System ready for predictions!")

    app.run(debug=True, host='127.0.0.1', port=5000)
