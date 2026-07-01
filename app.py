import os
import pickle
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session
from flask_sqlalchemy import SQLAlchemy

app = Flask(__name__)
app.secret_key = "my_super_secret_master_key_123"

# --- DATABASE CONFIGURATION ---
# This creates a file called 'clinical_data.db' in your project folder
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///clinical_data.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

# --- DATABASE TABLES (MODELS) ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    records = db.relationship('History', backref='provider', lazy=True)

class History(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    disease_type = db.Column(db.String(50), nullable=False)
    prediction_result = db.Column(db.String(100), nullable=False)
    clinical_factors = db.Column(db.String(500), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

# Initialize the database file
with app.app_context():
    db.create_all()

# --- MACHINE LEARNING CONFIGURATION ---
FEATURES = {
    "diabetes": ["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"],
    "heart": ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"],
    "stroke": ["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status"],
    "kidney": ["Age of the patient", "Blood pressure (mm/Hg)", "Random blood glucose level (mg/dl)", "Blood urea (mg/dl)", "Serum creatinine (mg/dl)", "Cholesterol level", "Body Mass Index (BMI)"]
}

def load_model(disease_name):
    filepath = f"models/model_{disease_name}.pkl"
    if os.path.exists(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
    return None

def get_xai_factors(model, feature_names):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:3]
        return [f"{feature_names[i]} ({importances[i]*100:.1f}%)" for i in indices]
    return ["N/A"]

# --- ROUTE 1: SIGNUP SCREEN ---
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # Check database instead of dictionary
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            error = "This Provider ID is already registered. Please choose another."
        else:
            # Create a new user in the SQL database
            new_user = User(username=username, password=password)
            db.session.add(new_user)
            db.session.commit()
            return redirect(url_for('login'))
            
    return render_template('signup.html', error=error)

# --- ROUTE 2: SECURITY GATEWAY (LOGIN) ---
@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        # Verify against the SQL database
        user = User.query.filter_by(username=username, password=password).first()
        if user:
            session['logged_in'] = True
            session['username'] = user.username  # Remember WHO logged in
            session['user_id'] = user.id
            return redirect(url_for('home')) 
        else:
            error = "Invalid Provider ID or Password. Access Denied."
            
    return render_template('login.html', error=error)

# --- ROUTE 3: SECURE LOGOUT ---
@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

# --- ROUTE 4: CENTRAL DASHBOARD ---
@app.route('/')
def home():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    return render_template('index.html', provider_name=session.get('username'))

# --- ROUTE 5: PATIENT HISTORY LOG ---
@app.route('/history')
def history():
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    # Fetch only the records belonging to the logged-in doctor
    provider = User.query.get(session['user_id'])
    medical_records = provider.records
    
    return render_template('history.html', records=medical_records, provider_name=provider.username)

# --- ROUTE 6: PAGE VIEWING ROUTES ---
@app.route('/diabetes')
def diabetes_page():
    if not session.get('logged_in'): return redirect(url_for('login'))
    return render_template('diabetes.html')

@app.route('/heart')
def heart_page():
    if not session.get('logged_in'): return redirect(url_for('login'))
    return render_template('heart.html')

@app.route('/stroke')
def stroke_page():
    if not session.get('logged_in'): return redirect(url_for('login'))
    return render_template('stroke.html')

@app.route('/kidney')
def kidney_page():
    if not session.get('logged_in'): return redirect(url_for('login'))
    return render_template('kidney.html')

# --- ROUTE 7: MULTI-DISEASE DIAGNOSTIC PIPELINE ---
@app.route('/predict/<disease>', methods=['POST'])
def predict(disease):
    if not session.get('logged_in'): 
        return redirect(url_for('login'))

    if disease not in FEATURES:
        return "Error: Diagnostic engine unrecognized.", 404
        
    model = load_model(disease)
    if not model:
        return f"Error: Pre-trained model matrix for '{disease}' was not found in /models.", 500

    try:
        input_data = []
        feature_list = FEATURES[disease]
        
        for field in feature_list:
            val = request.form.get(field, '0').strip()
            input_data.append(float(val) if val else 0.0)
            
        final_features = np.array([input_data])
        prediction = model.predict(final_features)[0]
        top_factors = get_xai_factors(model, feature_list)
        
        result_text = "High Risk Level Detected" if prediction == 1 else "Normal / Low Risk Bounds"
        css_status = "risk-high" if prediction == 1 else "risk-low"
        
        # --- NEW: SAVE THE RECORD TO THE DATABASE ---
        new_record = History(
            user_id=session['user_id'],
            disease_type=disease.capitalize(),
            prediction_result=result_text,
            clinical_factors=", ".join(top_factors)
        )
        db.session.add(new_record)
        db.session.commit()
        # --------------------------------------------
        
        return render_template(
            f"{disease}.html",
            prediction_text=result_text,
            css_class=css_status,
            explainable_ai=top_factors
        )
        
    except Exception as e:
        return f"Pipeline Execution Exception: {str(e)}", 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)