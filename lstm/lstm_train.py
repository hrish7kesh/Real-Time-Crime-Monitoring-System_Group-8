# lstm_train.py
import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import pad_sequences, to_categorical
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import matplotlib.pyplot as plt
import json

# === GET CORRECT PATHS ===
script_dir = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(script_dir, "features")
models_dir = os.path.join(script_dir, "models")
results_dir = os.path.join(script_dir, "results")

# === Define Crime Categories ===
CRIME_CATEGORIES = {
    0: "Normal Activity",
    1: "Violence/Assault", 
    2: "Explosion",
    3: "Theft"
}

NUM_CLASSES = len(CRIME_CATEGORIES)

def extract_label_from_filename(filename):
    """Extract label from filename based on keywords"""
    filename_lower = filename.lower()
    
    keyword_to_label = {
        'normal': 0,
        'fight': 1,
        'assault': 1,
        'violence': 1,
        'explosion': 2,
        'blast': 2,
        'fire': 2,
        'arson': 2,
        'theft': 3,
        'robbery': 3,
        'steal': 3,
        'burglary': 3
    }
    
    for keyword, label in keyword_to_label.items():
        if keyword in filename_lower:
            return label
    
    print(f"⚠️  Warning: Could not identify category for '{filename}', defaulting to Normal Activity")
    return 0

# === 1. Load extracted features ===
print(f"Script location: {script_dir}")
print(f"Looking for features in: {data_dir}")
print("="*60)

if not os.path.exists(data_dir):
    print(f"❌ ERROR: Features directory not found at: {data_dir}")
    exit(1)

X, y = [] , []
label_counts = {i: 0 for i in range(NUM_CLASSES)}

feature_files = [f for f in os.listdir(data_dir) if f.endswith(".npy")]

if len(feature_files) == 0:
    print(f"❌ ERROR: No .npy files found in {data_dir}")
    exit(1)

print(f"Found {len(feature_files)} .npy files\n")

for file in feature_files:
    feature_path = os.path.join(data_dir, file)
    
    try:
        feature = np.load(feature_path)
        X.append(feature)
        
        label = extract_label_from_filename(file)
        y.append(label)
        label_counts[label] += 1
        
    except Exception as e:
        print(f"❌ Error loading {file}: {e}")
        continue

# Pad sequences
X = pad_sequences(X, dtype='float32', padding='post')
y = np.array(y)

print(f"✅ Loaded {len(X)} feature files")
print(f"   X shape: {X.shape}, y shape: {y.shape}")
print(f"\n📊 Dataset Composition:")
print("-"*60)
for label_idx, count in label_counts.items():
    percentage = (count / len(y)) * 100 if len(y) > 0 else 0
    print(f"   {CRIME_CATEGORIES[label_idx]:20} : {count:3} samples ({percentage:5.1f}%)")
print("="*60)

if len(X) == 0:
    print("❌ ERROR: No features loaded!")
    exit(1)

# === 2. Convert labels to categorical ===
y_categorical = to_categorical(y, num_classes=NUM_CLASSES)

# === 3. Split data ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y_categorical, 
    test_size=0.2, 
    random_state=42, 
    stratify=y
)

print(f"\n📁 Data Split:")
print(f"   Train samples: {len(X_train)}")
print(f"   Test samples:  {len(X_test)}")

# === 4. Build Model ===
print("\n🏗️  Building model...")
model = Sequential([
    LSTM(128, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
    Dropout(0.3),
    LSTM(64, return_sequences=False),
    Dropout(0.3),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(NUM_CLASSES, activation='softmax')
])

model.compile(
    optimizer='adam', 
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# === 5. Train ===
print("\n🚀 Training model...")
print("="*60)

history = model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test),
    verbose=1
)

# === 6. Evaluate ===
print("\n" + "="*60)
loss, acc = model.evaluate(X_test, y_test, verbose=0)
print(f"✅ Test Accuracy: {acc * 100:.2f}%")
print(f"   Test Loss: {loss:.4f}")
print("="*60)

# === 7. Classification Report (FIXED) ===
print("\n📊 Classification Report:")
print("-"*60)

y_pred_probs = model.predict(X_test, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
y_test_labels = np.argmax(y_test, axis=1)

target_names = [CRIME_CATEGORIES[i] for i in range(NUM_CLASSES)]

# Only include classes present in test set
unique_classes = np.unique(np.concatenate([y_test_labels, y_pred]))
filtered_target_names = [CRIME_CATEGORIES[i] for i in unique_classes]

try:
    print(classification_report(y_test_labels, y_pred, 
                               labels=unique_classes,
                               target_names=filtered_target_names,
                               zero_division=0))
except Exception as e:
    print(f"⚠️ Could not generate full classification report: {e}")
    print("\nBasic accuracy metrics:")
    correct = np.sum(y_pred == y_test_labels)
    total = len(y_test_labels)
    print(f"  Correct predictions: {correct}/{total}")
    print(f"  Accuracy: {(correct/total)*100:.2f}%")

# === 8. Save Model (FIXED) ===
os.makedirs(models_dir, exist_ok=True)

model_path = os.path.join(models_dir, "crime_classification_model.keras")
model.save(model_path)
print(f"\n💾 Model saved: {model_path}")

# Also save as .h5
h5_path = os.path.join(models_dir, "crime_classification_model.h5")
model.save(h5_path)
print(f"💾 Model also saved as: {h5_path}")

# Save categories
categories_path = os.path.join(models_dir, "crime_categories.json")
with open(categories_path, "w") as f:
    json.dump(CRIME_CATEGORIES, f, indent=2)
print(f"💾 Categories saved: {categories_path}")

# Save history
history_path = os.path.join(models_dir, "model_history.json")
with open(history_path, "w") as f:
    json.dump(history.history, f, indent=2)
print(f"💾 History saved: {history_path}")

# === 9. Visualizations ===
os.makedirs(results_dir, exist_ok=True)

# Accuracy plot
plt.figure(figsize=(10, 5))
plt.plot(history.history['accuracy'], label='Train Acc', linewidth=2)
plt.plot(history.history['val_accuracy'], label='Val Acc', linewidth=2)
plt.legend(fontsize=12)
plt.title('Model Accuracy Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(results_dir, 'accuracy_plot.png'), dpi=150, bbox_inches='tight')
print(f"📈 Accuracy plot saved")

# Loss plot
plt.figure(figsize=(10, 5))
plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
plt.plot(history.history['val_loss'], label='Val Loss', linewidth=2)
plt.legend(fontsize=12)
plt.title('Model Loss Over Epochs', fontsize=14, fontweight='bold')
plt.xlabel('Epoch', fontsize=12)
plt.ylabel('Loss', fontsize=12)
plt.grid(True, alpha=0.3)
plt.savefig(os.path.join(results_dir, 'loss_plot.png'), dpi=150, bbox_inches='tight')
print(f"📈 Loss plot saved")

# Confusion Matrix (only for classes in test set)
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test_labels, y_pred, labels=unique_classes)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=filtered_target_names)
disp.plot(cmap='Blues', values_format='d')
plt.title("Confusion Matrix", fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'), dpi=150, bbox_inches='tight')
print(f"📊 Confusion matrix saved")

# === 10. Per-class accuracy ===
print("\n📌 Per-Class Accuracy:")
print("-"*60)
for i in unique_classes:
    mask = y_test_labels == i
    if np.sum(mask) > 0:
        class_acc = np.mean(y_pred[mask] == i)
        print(f"   {CRIME_CATEGORIES[i]:20} : {class_acc*100:5.2f}% ({np.sum(mask)} samples)")

print("\n" + "="*60)
print("🎉 Training complete! All results saved.")
print("="*60)

# === 11. Sample Predictions ===
print("\n🔍 Sample Predictions on Test Set:")
print("-"*60)
num_samples = min(5, len(X_test))
if num_samples > 0:
    sample_indices = np.random.choice(len(X_test), num_samples, replace=False)

    for idx in sample_indices:
        true_label = y_test_labels[idx]
        pred_label = y_pred[idx]
        confidence = y_pred_probs[idx][pred_label] * 100
        
        status = "✅" if true_label == pred_label else "❌"
        print(f"{status} True: {CRIME_CATEGORIES[true_label]:20} | Predicted: {CRIME_CATEGORIES[pred_label]:20} | Confidence: {confidence:5.1f}%")

print("="*60)