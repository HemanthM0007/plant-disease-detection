import os
import sys
import json
import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights

def main():
    parser = argparse.ArgumentParser(description="Train MobileNetV3 for Plant Disease Detection")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs to train")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size for training")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--dry-run", action="store_true", help="Run a quick check of 5 steps to verify pipeline")
    args = parser.parse_args()

    # Paths
    train_dir = os.path.join("New Plant Diseases Dataset(Augmented)", "New Plant Diseases Dataset(Augmented)", "train")
    valid_dir = os.path.join("New Plant Diseases Dataset(Augmented)", "New Plant Diseases Dataset(Augmented)", "valid")
    
    if not os.path.exists(train_dir) or not os.path.exists(valid_dir):
        print(f"Error: Dataset paths do not exist. Please check your workspace.")
        print(f"Train directory searched: {train_dir}")
        sys.exit(1)

    print("Setting up device...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    valid_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    print("Loading datasets...")
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    valid_dataset = datasets.ImageFolder(valid_dir, transform=valid_transform)

    # Save class names
    classes = train_dataset.classes
    print(f"Detected {len(classes)} classes.")
    with open("class_indices.json", "w") as f:
        json.dump(classes, f, indent=4)
    print("Saved class mappings to class_indices.json")

    # Dataloaders
    num_workers = min(4, os.cpu_count() or 0)
    print(f"Using {num_workers} dataloader workers.")
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True
    )
    valid_loader = DataLoader(
        valid_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True
    )

    print("Initializing model...")
    # Load MobileNetV3-Large pre-trained model
    weights = MobileNet_V3_Large_Weights.DEFAULT
    model = mobilenet_v3_large(weights=weights)
    
    # Replace last layer of classifier
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(classes))
    
    model = model.to(device)

    # Loss, Optimizer, and Scheduler
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == "cuda"))

    # Dry run limit
    max_train_batches = 5 if args.dry_run else len(train_loader)
    max_valid_batches = 5 if args.dry_run else len(valid_loader)
    
    if args.dry_run:
        print("--- RUNNING IN DRY RUN MODE (5 steps only) ---")
        args.epochs = 1

    best_val_acc = 0.0

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 20)
        
        # Training Phase
        model.train()
        running_loss = 0.0
        running_corrects = 0
        total_samples = 0
        
        t0 = time.time()
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            if batch_idx >= max_train_batches:
                break
                
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            _, preds = torch.max(outputs, 1)
            running_loss += loss.item() * inputs.size(0)
            running_corrects += torch.sum(preds == targets.data).item()
            total_samples += inputs.size(0)
            
            if (batch_idx + 1) % 10 == 0 or batch_idx == max_train_batches - 1:
                acc = running_corrects / total_samples
                print(f"Train Batch [{batch_idx+1}/{max_train_batches}] | Loss: {loss.item():.4f} | Acc: {acc:.4f}")
                
        epoch_train_loss = running_loss / total_samples
        epoch_train_acc = running_corrects / total_samples
        epoch_time = time.time() - t0
        
        print(f"Epoch {epoch+1} Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.4f} | Time: {epoch_time:.2f}s")
        
        # Validation Phase
        model.eval()
        val_loss = 0.0
        val_corrects = 0
        val_samples = 0
        
        t1 = time.time()
        with torch.no_grad():
            for batch_idx, (inputs, targets) in enumerate(valid_loader):
                if batch_idx >= max_valid_batches:
                    break
                    
                inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                
                with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    
                _, preds = torch.max(outputs, 1)
                val_loss += loss.item() * inputs.size(0)
                val_corrects += torch.sum(preds == targets.data).item()
                val_samples += inputs.size(0)
                
        epoch_val_loss = val_loss / val_samples
        epoch_val_acc = val_corrects / val_samples
        val_time = time.time() - t1
        
        print(f"Epoch {epoch+1} Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.4f} | Time: {val_time:.2f}s")
        
        scheduler.step()
        
        # Save best model
        if not args.dry_run and epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), "best_plant_disease_model.pth")
            print(f"New best model saved to best_plant_disease_model.pth with Val Acc: {best_val_acc:.4f}")
            
    if args.dry_run:
        print("\nDry run completed successfully!")
    else:
        print(f"\nTraining completed! Best Validation Accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    main()
