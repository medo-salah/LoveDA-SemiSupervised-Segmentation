import os
import json
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import time

# Local imports
from . import config
from .dataset import LoveDADataset, get_transforms, get_val_transforms
from .model import get_model
from .loss import PartialCrossEntropyLoss

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    pbar = tqdm(loader, desc="Training")
    
    for images, masks, point_masks in pbar:
        images = images.to(device)
        masks = masks.to(device)
        point_masks = point_masks.to(device)
        
        optimizer.zero_grad()
        
        outputs = model(images)
        loss = criterion(outputs, masks, point_masks)
        
        loss.backward()
        optimizer.step()
        
        current_loss = loss.item()
        total_loss += current_loss
        pbar.set_postfix(loss=current_loss)
        
        # Optional: Empty cache if memory is tight, though might slow down training
        # torch.cuda.empty_cache()
        
    return total_loss / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for images, masks, point_masks in tqdm(loader, desc="Validation"):
            images = images.to(device)
            masks = masks.to(device)
            point_masks = point_masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, masks, point_masks)
            
            total_loss += loss.item()
            
    return total_loss / len(loader)

def run_training():
    print(f"Starting training on device: {config.DEVICE}")
    
    # 1. Dataset & Loader
    train_dataset = LoveDADataset(
        mode='Train', 
        transform=get_transforms(config.IMAGE_SIZE),
        point_ratio=config.POINT_RATIO
    )
    val_dataset = LoveDADataset(
        mode='Val', 
        transform=get_val_transforms(config.IMAGE_SIZE),
        point_ratio=config.POINT_RATIO
    )
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True, 
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False, 
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    # 2. Model
    model = get_model(num_classes=config.NUM_CLASSES)
    model.to(config.DEVICE)
    
    # 3. Loss & Optimizer
    criterion = PartialCrossEntropyLoss(ignore_index=config.IGNORE_INDEX)
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    # 4. Training Loop
    history = {'train_loss': [], 'val_loss': []}
    best_loss = float('inf')
    
    for epoch in range(config.EPOCHS):
        print(f"\nEpoch {epoch+1}/{config.EPOCHS}")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, config.DEVICE)
        val_loss = validate(model, val_loader, criterion, config.DEVICE)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        
        # Save Best Model
        if val_loss < best_loss:
            best_loss = val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), os.path.join("models", "best_model.pth"))
            print("Saved Best Model!")
            
    # Save history
    with open(os.path.join("models", "history.json"), "w") as f:
        json.dump(history, f)

    print("Training Complete.")
    return history, model, val_loader

if __name__ == "__main__":
    # Optimize for RTX 3050 (Ampere architecture)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        
    run_training()
