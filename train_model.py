import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
import joblib
from pathlib import Path
import csv

DATA_DIR = Path("data")

def load_csv(path, label):
    try:
        # Try reading with error handling for malformed CSV
        df = pd.read_csv(path, on_bad_lines='skip', encoding='utf-8', quoting=csv.QUOTE_MINIMAL)

        # If CSV has multiple columns, try to find text column
        if df.shape[1] > 1:
            # Look for common text column names
            text_columns = ['text', 'content', 'article', 'title', 'headline', 'news']
            for col in text_columns:
                if col in df.columns:
                    texts = df[col].astype(str).tolist()
                    break
            else:
                # If no common text column found, use first column
                texts = df.iloc[:, 0].astype(str).tolist()
        else:
            # Single column CSV
            texts = df.iloc[:, 0].astype(str).tolist()

        print(f"  Loaded {len(texts)} samples from {path}")
        return pd.DataFrame({"text": texts, "label": label})

    except Exception as e:
        print(f" Error reading {path}: {e}")
        print("Trying alternative CSV reading method...")

        # Alternative method: read line by line
        try:
            texts = []
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                next(reader)  # Skip header
                for row in reader:
                    if row:  # Skip empty rows
                        # Take first non-empty field as text
                        text = next((field for field in row if field.strip()), "")
                        if text:
                            texts.append(text)

            print(" Loaded {len(texts)} samples from {path} (alternative method)")
            return pd.DataFrame({"text": texts, "label": label})

        except Exception as e2:
            print(f"  Failed to read {path} with alternative method: {e2}")
            return pd.DataFrame(columns=["text", "label"])

def main():
    print(" Starting Fake News Detection Model Training...")

    # Load all CSVs
    real = load_csv(DATA_DIR / "real.csv", "real")
    fake = load_csv(DATA_DIR / "fake.csv", "fake")

    # Check if we have enough data
    if len(real) == 0 or len(fake) == 0:
        print("  Error: Could not load sufficient data from CSV files")
        print(f"   Real articles loaded: {len(real)}")
        print(f"   Fake articles loaded: {len(fake)}")
        return

    df = pd.concat([real, fake], ignore_index=True)
    print("f  Total dataset size: {len(df)} articles")

    # Balance dataset
    min_n = min(len(real), len(fake))
    print(f" Balancing dataset to {min_n} samples per class")

    balanced = pd.concat([
        df[df["label"] == "real"].sample(min_n, random_state=42),
        df[df["label"] == "fake"].sample(min_n, random_state=42),
    ], ignore_index=True)

    print(f" Balanced dataset: {len(balanced)} articles")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        balanced["text"], balanced["label"],
        test_size=0.2, random_state=42, stratify=balanced["label"]
    )

    print(f" Training samples: {len(X_train)}")
    print(f" Testing samples: {len(X_test)}")

    # Create and train model
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000, stop_words='english')),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ])

    print(" Training model...")
    model.fit(X_train, y_train)

    # Evaluate model
    preds = model.predict(X_test)
    accuracy = accuracy_score(y_test, preds)

    print(" MODEL PERFORMANCE REPORT")
    print("=" * 50)
    print(f"  Accuracy: {accuracy * 100:.2f}%")
    print("  Detailed Classification Report:")
    print(classification_report(y_test, preds))

    # Save model
    joblib.dump(model, "model.pkl")
    print(f" Model saved as: model.pkl")

    # Test prediction with sample text
    sample_text = "This is a sample news article for testing the model."
    sample_pred = model.predict([sample_text])[0]
    print(f" Sample test prediction: '{sample_text}' → {sample_pred}")

if __name__ == "__main__":
    main()
