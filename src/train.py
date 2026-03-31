# src/train.py

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, WeightedRandomSampler, Subset, ConcatDataset
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
import argparse
import os
import numpy as np

# --- 1. ADD AMP IMPORTS ---
from torch.cuda.amp import autocast, GradScaler 

from dataset import DeepfakeDataset
from model import DeepfakeDetector

# Global config for frame count
NUM_FRAMES = 32

# --- 2. UPDATE train_one_epoch ---
def train_one_epoch(model, dataloader, optimizer, criterion, device, scaler): # <-- Add scaler
    model.train()
    total_loss = 0.0
    
    for batch in tqdm(dataloader, desc="Training"):
        optimizer.zero_grad()
        
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels = batch.pop("label")
        
        # --- START OF AMP CHANGES ---
        # Casts operations to float16
        with autocast():
            outputs = model(**batch).squeeze(1) # Keep the squeeze(1) fix
            loss = criterion(outputs, labels)
        
        # Scales the loss to prevent underflow
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # --- END OF AMP CHANGES ---
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device, desc="Validating"):
    model.eval()
    total_loss = 0.0
    all_labels, all_preds = [], []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=desc):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            labels = batch.pop("label")
            
            # No AMP here, but keep the squeeze(1) fix
            outputs = model(**batch).squeeze(1) 
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(torch.sigmoid(outputs).cpu().numpy())
    
    if len(np.unique(all_labels)) < 2:
        print(f"Warning: ROC AUC score is not defined for {desc} (only one class present in batch).")
        return total_loss / len(dataloader), 0.5
            
    auc = roc_auc_score(all_labels, all_preds)
    return total_loss / len(dataloader), auc

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # --- START OF DOMAIN-MIXING STRATEGY ---
    
    print(f"Loading DFDC training data from {args.train_data}...")
    dfdc_dataset = DeepfakeDataset(data_path=args.train_data, is_train=True)
    
    print(f"Loading Celeb-DF data from {args.test_data}...")
    celeb_dataset_for_train = DeepfakeDataset(data_path=args.test_data, is_train=True) 
    celeb_dataset_for_val = DeepfakeDataset(data_path=args.test_data, is_train=False)

    val_percent = 0.20
    celeb_size = len(celeb_dataset_for_train)
    val_size = int(np.floor(val_percent * celeb_size))
    train_size = celeb_size - val_size
    
    indices = list(range(celeb_size))
    np.random.seed(42)
    np.random.shuffle(indices)
    celeb_train_indices, celeb_val_indices = indices[val_size:], indices[:val_size]

    celeb_train_set = Subset(celeb_dataset_for_train, celeb_train_indices)
    celeb_val_set = Subset(celeb_dataset_for_val, celeb_val_indices) 
    
    print(f"DFDC clips: {len(dfdc_dataset)}")
    print(f"Celeb-DF train clips: {len(celeb_train_set)}")
    print(f"Celeb-DF VALIDATION clips: {len(celeb_val_set)} (This is our new test!)")

    train_dataset = ConcatDataset([dfdc_dataset, celeb_train_set])
    print(f"Total clips for training: {len(train_dataset)}")
    
    val_dataset = celeb_val_set

    # --- START OF SAMPLER LOGIC ---
    print("Calculating sampler weights for combined training data...")
    
    dfdc_labels = dfdc_dataset.labels
    celeb_train_labels = [celeb_train_set.dataset.labels[i] for i in celeb_train_set.indices]
    
    train_labels = dfdc_labels + celeb_train_labels
    
    class_counts = np.bincount(np.array(train_labels).astype(int))
    print(f"Combined training has {class_counts[0]} fakes and {class_counts[1]} reals.")
    
    class_weights = 1. / class_counts
    sample_weights = [class_weights[int(label)] for label in train_labels]
    
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler, 
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=args.batch_size, 
        shuffle=False, 
        num_workers=4, 
        pin_memory=True
    )
    # --- END OF SAMPLER LOGIC ---
    
    # --- Model ---
    model = DeepfakeDetector(num_frames=NUM_FRAMES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()

    # --- 3. INITIALIZE SCALER ---
    scaler = GradScaler()

    best_val_auc = 0.0
    os.makedirs('checkpoints', exist_ok=True)
    checkpoint_path = 'checkpoints/best_model.pth'

    for epoch in range(args.epochs):
        print(f"--- Epoch {epoch+1}/{args.epochs} ---")
        
        # --- 4. PASS SCALER ---
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler)
        
        val_loss, val_auc = validate(model, val_loader, criterion, device, desc="Validating (Celeb-DF)")
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
        
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"✨ New best model saved to {checkpoint_path} (AUC: {val_auc:.4f})")

    print(f"\n--- Training Complete ---")
    print(f"============================================================")
    print(f" FINAL GENERALIZATION SCORE (AUC on Celeb-DF holdout): {best_val_auc:.4f} ")
    print(f"============================================================")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_data", type=str, default="preprocessed_data/dfdc_train", help="Path to preprocessed DFDC training data.")
    parser.add_argument("--test_data", type=str, default="preprocessed_data/celebdf_test", help="Path to preprocessed Celeb-DF data (will be split).")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    
    main(args)