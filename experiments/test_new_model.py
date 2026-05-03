import os
import cv2
import joblib
import pandas as pd
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# 1. Load the Model, Classes, and Image Size
model_path = "models/best_cnn_feature_model.pkl"
class_names_path = "models/class_names.pkl"
img_size_path = "models/img_size.pkl"

print("Loading model and CNN feature extractor...")
model = joblib.load(model_path)
class_names = joblib.load(class_names_path)
IMG_SIZE = joblib.load(img_size_path)

feature_extractor = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

# 2. Setup paths
test_dir = "data/testing_new_model"
csv_path = os.path.join(test_dir, "Facial Skin Condition Dataset.csv")

df = pd.read_csv(csv_path)

predictions_list = []

# 3. Predict on each image
print(f"Testing {len(df)} subjects...")

for index, row in df.iterrows():
    subject_id = str(row['id'])
    # We will test on the 'front' image for simplicity, or we could test all.
    # Let's test the front image
    front_img_path = os.path.join(test_dir, subject_id, "front.jpg")
    
    if not os.path.exists(front_img_path):
        print(f"Missing image: {front_img_path}")
        continue
        
    img = cv2.imread(front_img_path)
    if img is None:
        continue
        
    # Preprocess image
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = np.expand_dims(img, axis=0)
    img = preprocess_input(img)
    
    # Extract CNN Features
    features = feature_extractor.predict(img, verbose=0)
    
    # Predict with ensemble model
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(features)[0]
        top_idx = np.argmax(probabilities)
        predicted_condition = class_names[top_idx]
        confidence = probabilities[top_idx] * 100
    else:
        prediction = model.predict(features)[0]
        predicted_condition = class_names[prediction]
        confidence = 100.0  # Cannot get probability if hard voting
        
    predictions_list.append({
        "subject_id": subject_id,
        "gender": row['gender'],
        "predicted_condition": predicted_condition,
        "confidence_%": round(confidence, 2)
    })

# Save results
results_df = pd.DataFrame(predictions_list)
output_csv = os.path.join(test_dir, "predictions_output.csv")
results_df.to_csv(output_csv, index=False)

print(f"\nDone! Predictions saved to: {output_csv}")
print("Note: To calculate accuracy and a confusion matrix, you MUST add the true labels to your dataset!")
