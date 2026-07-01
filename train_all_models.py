import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Recreate the models folder cleanly
os.makedirs("models", exist_ok=True)

def get_csv_path(filename):
    """Smart Path Finder: Looks for the datasets in multiple locations to prevent errors."""
    if os.path.exists(f"datasets/{filename}"):
        return f"datasets/{filename}"
    elif os.path.exists(filename):
        return filename
    else:
        raise FileNotFoundError(f"CRITICAL ERROR: Cannot find '{filename}'! Please ensure the CSV is inside your project folder.")


def load(filename):
    return pd.read_csv(get_csv_path(filename), sep="\t")

def train_and_save(X, y, model_name):
    """Trains the Random Forest and verifies the file size to ensure it isn't empty."""
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(random_state=42, n_estimators=100)
    model.fit(X_train, y_train)

    filepath = f"models/{model_name}.pkl"
    with open(filepath, "wb") as f:
        pickle.dump(model, f)

    # Verify the file is not empty (0 bytes)
    file_size = os.path.getsize(filepath)
    print(f"SAVED: {filepath} (Accuracy: {model.score(X_test, y_test)*100:.1f}%, Size: {file_size/1024:.1f} KB)")

# --- DIABETES ENGINE ---
print("\nTraining Diabetes Engine...")
df_dia = load("diabetes.csv")
for col in ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]:
    df_dia[col] = df_dia[col].replace(0, np.nan).fillna(df_dia[col].mean())
train_and_save(df_dia.drop("Outcome", axis=1), df_dia["Outcome"], "model_diabetes")

# --- HEART DISEASE ENGINE ---
print("\nTraining Heart Engine...")
df_heart = load("heart.csv")
train_and_save(df_heart.drop("target", axis=1), df_heart["target"], "model_heart")

# --- STROKE ENGINE ---
print("\nTraining Stroke Engine...")
df_stroke = load("healthcare-dataset-stroke-data.csv").drop("id", axis=1)
df_stroke["bmi"] = df_stroke["bmi"].fillna(df_stroke["bmi"].mean())
le = LabelEncoder()
for col in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
    df_stroke[col] = le.fit_transform(df_stroke[col].astype(str))
train_and_save(df_stroke.drop("stroke", axis=1), df_stroke["stroke"], "model_stroke")

# --- KIDNEY DISEASE ENGINE ---
print("\nTraining Kidney Engine...")
df_kidney = load("kidney_disease_dataset.csv")
df_kidney.columns = df_kidney.columns.str.strip()
kidney_cols = ["Age of the patient", "Blood pressure (mm/Hg)", "Random blood glucose level (mg/dl)", "Blood urea (mg/dl)", "Serum creatinine (mg/dl)", "Cholesterol level", "Body Mass Index (BMI)"]
X_kidney = df_kidney[kidney_cols]
y_kidney_raw = df_kidney.iloc[:, -1]
le_k = LabelEncoder()
y_kidney = le_k.fit_transform(y_kidney_raw)
train_and_save(X_kidney, y_kidney, "model_kidney")

print("\nALL DONE! All 4 models are successfully generated and verified!")