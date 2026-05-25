import os
import sys
import json
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import mobilenet_v3_large

def main():
    model_path = "best_plant_disease_model.pth"
    class_mapping_path = "class_indices.json"
    test_dir = os.path.join("test", "test")

    if not os.path.exists(model_path):
        print(f"Error: Model checkpoint '{model_path}' not found. Please train the model first.")
        sys.exit(1)
        
    if not os.path.exists(class_mapping_path):
        print(f"Error: Class mapping '{class_mapping_path}' not found.")
        sys.exit(1)

    if not os.path.exists(test_dir):
        print(f"Error: Test directory '{test_dir}' not found.")
        sys.exit(1)

    # Load class mapping
    with open(class_mapping_path, "r") as f:
        classes = json.load(f)
    print(f"Loaded class mapping for {len(classes)} classes.")

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize model
    print("Loading model architecture...")
    model = mobilenet_v3_large()
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(classes))
    
    # Load state dict
    print("Loading weights...")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Define transforms
    predict_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Find test images
    test_images = [f for f in os.listdir(test_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not test_images:
        print(f"No images found in {test_dir}")
        sys.exit(1)

    print(f"Found {len(test_images)} test images. Starting inference...")
    results = []

    with torch.no_grad():
        for img_name in test_images:
            img_path = os.path.join(test_dir, img_name)
            try:
                # Open image
                image = Image.open(img_path).convert('RGB')
                
                # Transform and add batch dimension
                input_tensor = predict_transform(image).unsqueeze(0).to(device)
                
                # Predict
                outputs = model(input_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, pred_idx = torch.max(probabilities, dim=1)
                
                confidence = confidence.item()
                pred_idx = pred_idx.item()
                pred_class = classes[pred_idx]
                
                print(f"Image: {img_name:<30} | Prediction: {pred_class:<40} | Confidence: {confidence:.4f}")
                results.append((img_name, pred_class, f"{confidence:.4f}"))
                
            except Exception as e:
                print(f"Failed to process {img_name}: {e}")

    # Save to CSV
    csv_path = "test_predictions.csv"
    with open(csv_path, "w") as f:
        f.write("Image,Predicted_Class,Confidence\n")
        for img_name, pred_class, conf in results:
            # Escape commas in predictions if any
            safe_class = f'"{pred_class}"' if "," in pred_class else pred_class
            f.write(f"{img_name},{safe_class},{conf}\n")
            
    print(f"\nSaved test predictions to {csv_path}")

if __name__ == "__main__":
    main()
