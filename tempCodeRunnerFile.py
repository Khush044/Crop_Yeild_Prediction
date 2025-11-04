from flask import Flask, render_template, request, jsonify
from flask_sqlalchemy import SQLAlchemy
import pickle
import numpy as np

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///predictions.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

class PredictionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    moisture = db.Column(db.Float)
    temp = db.Column(db.Float)
    ph = db.Column(db.Float)
    nitrogen = db.Column(db.Float)
    phosphorus = db.Column(db.Float)
    potassium = db.Column(db.Float)
    rainfall = db.Column(db.Float)
    humidity = db.Column(db.Float)
    predicted_yield = db.Column(db.Float)

with app.app_context():
    db.create_all()

# Load model artifacts
with open('agri_model_rice_rf.pkl', 'rb') as f:
    artifacts = pickle.load(f)
model = artifacts['model']
scaler = artifacts['scaler']
features = artifacts['features']

def get_input_vector(form, features):
    # Collect frontend form fields
    web_inputs = {
        "moisture": float(form.get("moisture", 0)),
        "temp": float(form.get("temp", 0)),
        "ph": float(form.get("ph", 0)),
        "nitrogen": float(form.get("nitrogen", 0)),
        "phosphorus": float(form.get("phosphorus", 0)),
        "potassium": float(form.get("potassium", 0)),
        "rainfall": float(form.get("rainfall", 0)),
        "humidity": float(form.get("humidity", 0)),
    }
    # Manual engineering for all 23 features used in the model
    # Set static or default values for others or add UI for more fields
    d = {}
    # Map/calculate all features in the correct order
    d['area'] = 1                   # Placeholder, update or add to input form
    d['fertilizer'] = 0             # Placeholder
    d['pesticide'] = 0              # Placeholder
    d['N'] = web_inputs['nitrogen']
    d['P'] = web_inputs['phosphorus']
    d['K'] = web_inputs['potassium']
    d['pH'] = web_inputs['ph']
    d['avg_temp_c'] = web_inputs['temp']
    d['total_rainfall_mm'] = web_inputs['rainfall']
    d['avg_humidity_percent'] = web_inputs['humidity']
    d['fertilizer_per_area'] = 0    # Placeholder
    d['pesticide_per_area'] = 0     # Placeholder
    d['rain_temp_ratio'] = d['total_rainfall_mm'] / d['avg_temp_c'] if d['avg_temp_c'] else 0
    d['fert_rain_interaction'] = d['fertilizer'] * d['total_rainfall_mm']
    d['temp_humidity_index'] = d['avg_temp_c'] * d['avg_humidity_percent']
    d['npk_ratio'] = d['N'] / (d['P'] + d['K']) if (d['P'] + d['K']) else 0
    d['rainfall_log'] = np.log1p(d['total_rainfall_mm']) if d['total_rainfall_mm'] else 0
    d['fertilizer_log'] = np.log1p(d['fertilizer']) if d['fertilizer'] else 0
    # One-hot seasons (set Summer to 1, all others to 0 as example - adjust for your domain/input)
    d['season_Kharif     '] = 0
    d['season_Rabi       '] = 0
    d['season_Summer     '] = 1    # Only one active, based on sample
    d['season_Whole Year '] = 0
    d['season_Winter     '] = 0

    # Build vector in the same order as model.features
    return [d.get(f, 0) for f in features]

def predict_yield(input_vector):
    X = scaler.transform([input_vector])
    pred = model.predict(X)
    return round(float(pred[0]), 2)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        input_vector = get_input_vector(request.form, features)
        print("Prediction input:", input_vector)
        prediction = predict_yield(input_vector)

        record = PredictionRecord(
            moisture=float(request.form.get("moisture", 0)),
            temp=float(request.form.get("temp", 0)),
            ph=float(request.form.get("ph", 0)),
            nitrogen=float(request.form.get("nitrogen", 0)),
            phosphorus=float(request.form.get("phosphorus", 0)),
            potassium=float(request.form.get("potassium", 0)),
            rainfall=float(request.form.get("rainfall", 0)),
            humidity=float(request.form.get("humidity", 0)),
            predicted_yield=prediction,
        )
        db.session.add(record)
        db.session.commit()
        return jsonify({'prediction': prediction})

    except Exception as e:
        print("Error:", e)
        return jsonify({'error': str(e)})

if __name__ == "__main__":
    app.run(debug=True)
