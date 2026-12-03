import pandas as pd
import os

fake_path = "data/Fake.csv"
true_path = "data/True.csv"

if not os.path.exists(fake_path) or not os.path.exists(true_path):
    print("❌ Please download Fake.csv and True.csv from Kaggle and place them in the data/ folder.")
    exit()

# Load datasets
df_fake = pd.read_csv(fake_path)
df_true = pd.read_csv(true_path)

# Add labels
df_fake["label"] = "fake"
df_true["label"] = "real"

# Balance the dataset
min_count = min(len(df_fake), len(df_true))
df_fake_balanced = df_fake.sample(n=min_count, random_state=42)
df_true_balanced = df_true.sample(n=min_count, random_state=42)

# Combine balanced data
df_balanced = pd.concat([df_fake_balanced, df_true_balanced], axis=0)

# Shuffle the data
df_balanced = df_balanced.sample(frac=1, random_state=42).reset_index(drop=True)

# Save as new dataset
os.makedirs("data", exist_ok=True)
df_balanced.to_csv("data/news_balanced.csv", index=False)

print("Balanced dataset created!")
print(df_balanced["label"].value_counts())
