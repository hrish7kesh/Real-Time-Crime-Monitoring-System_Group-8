# lstm_predict.py
import numpy as np
from tensorflow.keras.models import load_model
import os
import json

# Get script directory
script_dir = os.path.dirname(os.path.abspath(__file__))

# Try to find the model
possible_model_names = [
    "crime_classification_model.keras",
    "lstm_model.keras",
    "crime_classification_model.h5",
    "lstm_model.h5"
]

MODEL_PATH = None
for model_name in possible_model_names:
    path = os.path.join(script_dir, "models", model_name)
    if os.path.exists(path):
        MODEL_PATH = path
        break

if MODEL_PATH is None:
    raise FileNotFoundError("No model file found in models/ folder!")

CATEGORIES_PATH = os.path.join(script_dir, "models", "crime_categories.json")

# Load categories with better error handling
CRIME_CATEGORIES = None

if os.path.exists(CATEGORIES_PATH):
    try:
        with open(CATEGORIES_PATH, 'r') as f:
            data = json.load(f)
            CRIME_CATEGORIES = {int(k): v for k, v in data.items()}
        print(f"✅ Loaded categories from {CATEGORIES_PATH}")
    except json.JSONDecodeError as e:
        print(f"⚠️ Error reading {CATEGORIES_PATH}: {e}")
        print("Using default categories instead.")
        CRIME_CATEGORIES = None
    except Exception as e:
        print(f"⚠️ Unexpected error loading categories: {e}")
        CRIME_CATEGORIES = None

# Fallback to default categories
if CRIME_CATEGORIES is None:
    print("⚠️ Using default crime categories")
    CRIME_CATEGORIES = {
        0: "Normal Activity",
        1: "Violence/Assault", 
        2: "Explosion",
        3: "Theft"
    }
    
    # Try to create the file
    try:
        os.makedirs(os.path.join(script_dir, "models"), exist_ok=True)
        with open(CATEGORIES_PATH, 'w') as f:
            json.dump({str(k): v for k, v in CRIME_CATEGORIES.items()}, f, indent=2)
        print(f"✅ Created {CATEGORIES_PATH}")
    except Exception as e:
        print(f"⚠️ Could not create categories file: {e}")

model = None

def load_prediction_model():
    global model
    if model is None:
        print(f"Loading model from {MODEL_PATH}...")
        model = load_model(MODEL_PATH)
        print("✅ Model loaded successfully!")
    return model

def predict_feature(feature_path):
    """
    Predict crime type from feature file
    
    Returns:
        category (str): Crime category name
        label (str): "Crime Detected" or "Normal Activity"  
        confidence (float): Confidence score
        all_probabilities (dict): Probabilities for all categories
    """
    try:
        model = load_prediction_model()
        
        # Load features
        if isinstance(feature_path, str):
            if not os.path.exists(feature_path):
                raise FileNotFoundError(f"Feature file not found: {feature_path}")
            features = np.load(feature_path)
        else:
            features = feature_path
        
        # Ensure correct shape
        if len(features.shape) == 2:
            features = np.expand_dims(features, axis=0)
        
        # Predict
        predictions = model.predict(features, verbose=0)
        
        # Get predicted class
        predicted_class = np.argmax(predictions[0])
        confidence = float(predictions[0][predicted_class])
        
        # Get category name
        category = CRIME_CATEGORIES.get(predicted_class, "Unknown")
        
        # Determine if crime
        is_crime = predicted_class != 0
        label = "Crime Detected" if is_crime else "Normal Activity"
        
        # All probabilities
        all_probabilities = {
            CRIME_CATEGORIES.get(i, f"Class_{i}"): float(predictions[0][i]) 
            for i in range(len(predictions[0]))
        }
        
        return category, label, confidence, all_probabilities
    
    except Exception as e:
        print(f"❌ Error in predict_feature: {e}")
        raise

def predict_feature_simple(feature_path):
    """Simple prediction returning formatted label and confidence"""
    category, label, confidence, _ = predict_feature(feature_path)
    
    if label == "Crime Detected":
        formatted_label = f"{label} - {category}"
    else:
        formatted_label = label
    
    return formatted_label, confidence

# Test
if __name__ == "__main__":
    import sys
    
    print(f"\n{'='*60}")
    print("Crime Detection Prediction Tool")
    print(f"{'='*60}")
    print(f"Model: {MODEL_PATH}")
    print(f"Categories: {CRIME_CATEGORIES}")
    print(f"{'='*60}\n")
    
    if len(sys.argv) < 2:
        print("Usage: python lstm_predict.py <feature_path>")
        print("\nExample: python lstm_predict.py features/fight1.npy")
        sys.exit(1)
    
    feature_path = sys.argv[1]
    
    if not os.path.exists(feature_path):
        print(f"❌ Error: File not found: {feature_path}")
        sys.exit(1)
    
    print(f"Analyzing: {feature_path}\n")
    
    try:
        category, label, confidence, all_probs = predict_feature(feature_path)
        
        print(f"🎯 PREDICTION RESULTS:")
        print(f"{'='*60}")
        print(f"Label:      {label}")
        print(f"Category:   {category}")
        print(f"Confidence: {confidence*100:.2f}%")
        print(f"\n📊 All Probabilities:")
        for cat, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
            bar = "█" * int(prob * 50)
            print(f"  {cat:20} : {prob*100:5.1f}% {bar}")
        print(f"{'='*60}\n")
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)