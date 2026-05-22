# app.py
import os
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
import time
from datetime import datetime
import math
import numpy as np
from flask import Flask, request, jsonify, send_file
from flask import send_from_directory
import json
# Model configuration
USE_LSTM_MODEL = True  # Use trained LSTM model for predictions

# Allow backend to access lstm folder
sys.path.append("../lstm")

from lstm_predict import predict_feature

# Firebase
import firebase_admin
from firebase_admin import credentials, db

app = Flask(__name__)
CORS(app)

# ---------- Firebase Setup ----------
firebase_creds = {
    "type": os.getenv("FIREBASE_TYPE", "service_account"),
    "project_id": os.getenv("FIREBASE_PROJECT_ID"),
    "private_key_id": os.getenv("FIREBASE_PRIVATE_KEY_ID"),
    "private_key": os.getenv("FIREBASE_PRIVATE_KEY", "").replace("\\n", "\n"),  # Convert \n to actual newlines
    "client_email": os.getenv("FIREBASE_CLIENT_EMAIL"),
    "client_id": os.getenv("FIREBASE_CLIENT_ID"),
    "auth_uri": os.getenv("FIREBASE_AUTH_URI", "https://accounts.google.com/o/oauth2/auth"),
    "token_uri": os.getenv("FIREBASE_TOKEN_URI", "https://oauth2.googleapis.com/token"),
    "auth_provider_x509_cert_url": os.getenv("FIREBASE_AUTH_PROVIDER_CERT_URL", "https://www.googleapis.com/oauth2/v1/certs"),
    "client_x509_cert_url": os.getenv("FIREBASE_CLIENT_CERT_URL")
}

# Initialize Firebase with credentials from environment
cred = credentials.Certificate(firebase_creds)
firebase_admin.initialize_app(cred, {
    "databaseURL": os.getenv("FIREBASE_DATABASE_URL")
})

# ---------- API Endpoints ----------
@app.route("/")
def home():
    return jsonify({
        "status": "Crime Detection API is running ✓",
        "model": "Multi-class LSTM Crime Classifier",
        "endpoints": {
            "/predict": "POST - Send feature_path to get prediction",
            "/latest-prediction": "GET - Get latest prediction from Firebase",
            "/test-firebase": "GET - Test Firebase connection",
            "/alerts": "GET - View crime alerts",
            "/predictions": "GET - View all predictions"
        }
    })

@app.route("/test-firebase")
def test_firebase():
    try:
        test_ref = db.reference("/test")
        test_ref.set({
            "message": "Firebase connected successfully!",
            "timestamp": time.time()
        })
        return jsonify({"success": "Firebase is working! Check your database."})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/alerts")
def get_alerts():
    try:
        alerts_ref = db.reference("/alerts")
        alerts = alerts_ref.get()
        return jsonify(alerts if alerts else {"message": "No alerts yet"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/predictions")
def get_predictions():
    try:
        predictions_ref = db.reference("/predictions")
        predictions = predictions_ref.get()
        return jsonify(predictions if predictions else {"message": "No predictions yet"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/latest-prediction", methods=["GET"])
def get_latest_prediction():
    """Get the most recent prediction from Firebase"""
    try:
        predictions_ref = db.reference("/predictions")
        predictions = predictions_ref.order_by_key().limit_to_last(1).get()
        
        if not predictions:
            return jsonify({
                "label": "No Data",
                "category": "Unknown",
                "is_crime": False,
                "confidence": 0.0,
                "timestamp": time.time(),
                "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            })
        
        latest_key = list(predictions.keys())[0]
        latest_prediction = predictions[latest_key]
        
        return jsonify(latest_prediction)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

def sanitize_for_firebase(obj):
    """Convert data to Firebase-safe JSON"""
    if isinstance(obj, dict):
        return {k: sanitize_for_firebase(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_for_firebase(item) for item in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        val = obj.item()
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return val
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    elif obj is None:
        return None
    else:
        return obj

@app.route("/predict", methods=["POST"])
def predict():
    """Main prediction endpoint using LSTM model"""
    data = request.json
    feature_path = data.get("feature_path")
    
    print(f"\n{'='*60}")
    print(f"Received prediction request")
    print(f"Feature path: {feature_path}")
    print(f"{'='*60}\n")

    if not feature_path:
        return jsonify({"error": "feature_path not provided"}), 400

    try:
        # Convert to absolute path if relative
        if not os.path.isabs(feature_path):
            base_dir = os.path.dirname(os.path.abspath(__file__))
            feature_path = os.path.join(base_dir, feature_path)
        
        if not os.path.exists(feature_path):
            return jsonify({
                "error": f"Feature file not found: {feature_path}",
                "timestamp": time.time()
            }), 404
        
        # Get prediction from LSTM model
        category, label, confidence, all_probs = predict_feature(feature_path)
        
        # Format label for display
        if label == "Crime Detected":
            display_label = f"{label} - {category}"
        else:
            display_label = label

        response = {
            "label": display_label,
            "category": category,
            "is_crime": label == "Crime Detected",
            "confidence": float(confidence),
            "all_probabilities": all_probs,
            "timestamp": time.time(),
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "feature_path": os.path.basename(feature_path)
        }
        
        # Sanitize and save to Firebase
        firebase_safe_response = sanitize_for_firebase(response)
        db.reference("/predictions").push(firebase_safe_response)

        if response["is_crime"]:
            db.reference("/alerts").push(firebase_safe_response)
            print(f"🚨 CRIME ALERT: {category} - Confidence: {confidence:.2%}")
        else:
            print(f"✅ Normal Activity - Confidence: {confidence:.2%}")

        return jsonify(response)
    
    except FileNotFoundError as e:
        return jsonify({
            "error": f"File not found: {str(e)}",
            "timestamp": time.time()
        }), 404
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "error": str(e),
            "timestamp": time.time()
        }), 500

@app.route("/demo")
def demo_page():
    """Serve the demo HTML page"""
    return send_file('templates/demo.html') 

@app.route("/predict-demo", methods=["POST"])
def predict_demo():
    """Prediction endpoint using trained LSTM model"""
    data = request.json
    feature_path = data.get("feature_path")

    if not feature_path:
        return jsonify({"error": "feature_path not provided"}), 400

    try:
        # Build absolute path
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        
        if not os.path.isabs(feature_path):
            feature_path = os.path.join(project_root, feature_path)
        
        if not os.path.exists(feature_path):
            return jsonify({"error": f"File not found"}), 404
        
        filename = os.path.basename(feature_path)
        print(f"🔍 Processing: {filename}")
        
        # Run LSTM prediction
        category, label, conf, all_probs = predict_feature(feature_path)
        
        # Determine if crime
        is_crime = (label == "Crime Detected" or category.lower() != "normal activity")
        
        # Convert confidence to percentage
        if conf > 1.0:
            confidence = conf  # Already in percentage
        else:
            confidence = conf * 100  # Convert from decimal
        
        # Ensure all_probs are in percentage format
        if max(all_probs.values()) <= 1.0:
            all_probs = {k: round(v * 100, 2) for k, v in all_probs.items()}
        else:
            all_probs = {k: round(v, 2) for k, v in all_probs.items()}
        
        # Format response label
        if is_crime:
            display_label = f"Crime Detected - {category}"
        else:
            display_label = "Normal Activity"

        response = {
            "label": display_label,
            "category": category,
            "is_crime": is_crime,
            "confidence": round(confidence, 2),
            "all_probabilities": all_probs,
            "timestamp": time.time(),
            "datetime": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "feature_path": filename
        }
        
        # Save to Firebase
        try:
            firebase_safe_response = sanitize_for_firebase(response)
            db.reference("/predictions").push(firebase_safe_response)
            
            if is_crime:
                db.reference("/alerts").push(firebase_safe_response)
                print(f"🚨 ALERT: {category} ({confidence:.1f}%)")
            else:
                print(f"✅ Normal Activity ({confidence:.1f}%)")
        except Exception as firebase_error:
            print(f"⚠️ Firebase error: {firebase_error}")

        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/list-samples", methods=["GET"])
def list_samples():
    """Get list of available sample files"""
    try:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(base_dir)
        features_dir = os.path.join(project_root, "lstm", "features")
        
        if not os.path.exists(features_dir):
            return jsonify({"error": "Features directory not found"}), 404
        
        # Get all .npy files
        files = sorted([f for f in os.listdir(features_dir) if f.endswith('.npy')])
        
        # Categorize them
        samples = {
            "assault": [f for f in files if "assault" in f.lower() or "fight" in f.lower()],
            "normal": [f for f in files if "normal" in f.lower()],
            "explosion": [f for f in files if "explosion" in f.lower()],
            "theft": [f for f in files if "theft" in f.lower() or "robbery" in f.lower()],
        }
        
        print(f"📁 Loaded {len(files)} samples")

        return jsonify(samples)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500
    
@app.route("/manifest.json")
def manifest():
    return send_file('manifest.json')

@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files (images, etc.)"""
    static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
    return send_from_directory(static_dir, filename)

# ---------- Run Server ----------
if __name__ == "__main__":
    print("\n" + "="*60)
    print("Crime Detection API Server Starting")
    print("="*60)
    print(f"Model: LSTM-based Multi-class Classifier")
    print(f"Dashboard: http://localhost:5000/demo")
    print(f"Firebase: Connected")
    print("="*60 + "\n")
    
    app.run(host='0.0.0.0', port=5000, debug=True)