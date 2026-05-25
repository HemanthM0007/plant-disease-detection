import os
import sys
import json
import shutil
import random
import torch
import torch.nn as nn
from flask import Flask, request, jsonify, render_template, send_from_directory
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_large

# Import disease database
from disease_info import DISEASE_DATABASE

# Initialize Flask app
app = Flask(__name__)

# Config
UPLOAD_FOLDER = os.path.join("static", "uploads")
SAMPLES_FOLDER = os.path.join("static", "samples")
TEST_SOURCE_FOLDER = os.path.join("test", "test")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["SAMPLES_FOLDER"] = SAMPLES_FOLDER

# Create required directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SAMPLES_FOLDER, exist_ok=True)

# Device setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Flask backend using device: {device}")

# Global model variables
model = None
classes = []
predict_transform = None

def load_ml_model():
    global model, classes, predict_transform
    
    # Load class mapping
    class_mapping_path = "class_indices.json"
    if not os.path.exists(class_mapping_path):
        print(f"Error: Class mapping file '{class_mapping_path}' not found. Please train the model first.")
        sys.exit(1)
        
    with open(class_mapping_path, "r") as f:
        classes = json.load(f)
    print(f"Loaded class mapping for {len(classes)} classes.")

    # Initialize model architecture
    model_path = "best_plant_disease_model.pth"
    if not os.path.exists(model_path):
        print(f"Error: Model checkpoint '{model_path}' not found. Please train the model first.")
        sys.exit(1)
        
    print("Loading model architecture...")
    model = mobilenet_v3_large()
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(classes))
    
    # Load weights
    print("Loading weights...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    print("Model loaded successfully!")

    # Define transforms
    predict_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

# Copy some sample images from test/test to static/samples on startup
def copy_sample_images():
    if not os.path.exists(TEST_SOURCE_FOLDER):
        print(f"Warning: Test source folder '{TEST_SOURCE_FOLDER}' not found. Skipping sample copy.")
        return

    # Check if samples folder is empty
    existing_samples = [f for f in os.listdir(SAMPLES_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if len(existing_samples) >= 8:
        return

    print("Copying test images to static/samples for frontend gallery...")
    all_test_images = [f for f in os.listdir(TEST_SOURCE_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    # Pick a variety of plants
    selected_images = []
    plants = set()
    
    # Shuffle to get different images
    random.shuffle(all_test_images)
    
    for img in all_test_images:
        # Extract plant name from prefix (e.g. TomatoHealthy1.JPG -> Tomato)
        plant_name = "".join([c for c in img if c.isalpha()])
        for p in ["Apple", "Corn", "Potato", "Tomato"]:
            if p in plant_name:
                plant_name = p
                break
        
        if plant_name not in plants or len(plants) < 4:
            selected_images.append(img)
            plants.add(plant_name)
            
        if len(selected_images) >= 8:
            break
            
    # Copy selected images
    for img in selected_images:
        src = os.path.join(TEST_SOURCE_FOLDER, img)
        dst = os.path.join(SAMPLES_FOLDER, img)
        shutil.copy2(src, dst)
        print(f"Copied sample: {img}")

# Load model and copy samples
load_ml_model()
copy_sample_images()

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/samples", methods=["GET"])
def get_samples():
    sample_images = [f for f in os.listdir(SAMPLES_FOLDER) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    return jsonify(sample_images)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files and "sample_name" not in request.form:
        return jsonify({"error": "No image uploaded or sample selected"}), 400

    temp_image_path = None

    # Case 1: Custom image uploaded
    if "image" in request.files:
        file = request.files["image"]
        if file.filename == "":
            return jsonify({"error": "Empty filename"}), 400
            
        # Generate safe filename
        ext = os.path.splitext(file.filename)[1]
        filename = f"upload_{int(random.random()*1000000)}{ext}"
        temp_image_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(temp_image_path)
        web_image_path = f"/static/uploads/{filename}"

    # Case 2: Clicked on a sample image
    else:
        sample_name = request.form["sample_name"]
        # Validate sample exists
        sample_path = os.path.join(app.config["SAMPLES_FOLDER"], sample_name)
        if not os.path.exists(sample_path):
            return jsonify({"error": "Sample image not found"}), 400
        temp_image_path = sample_path
        web_image_path = f"/static/samples/{sample_name}"

    try:
        # Open and preprocess image
        image = Image.open(temp_image_path).convert("RGB")
        input_tensor = predict_transform(image).unsqueeze(0).to(device)
        
        # Perform prediction
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, pred_idx = torch.max(probabilities, dim=1)
            
            confidence_val = confidence.item()
            pred_idx_val = pred_idx.item()
            class_name = classes[pred_idx_val]
            
        # Get details from database
        db_info = DISEASE_DATABASE.get(class_name, {
            "display_name": class_name.replace("___", " ").replace("_", " "),
            "plant": "Unknown",
            "status": "Unknown",
            "description": "No detailed description available for this class.",
            "remedies": ["No specific remedies found. Please consult an agricultural specialist."]
        })

        return jsonify({
            "success": True,
            "class_raw": class_name,
            "confidence": confidence_val,
            "display_name": db_info["display_name"],
            "plant": db_info["plant"],
            "status": db_info["status"],
            "description": db_info["description"],
            "remedies": db_info["remedies"],
            "image_url": web_image_path
        })
        
    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
