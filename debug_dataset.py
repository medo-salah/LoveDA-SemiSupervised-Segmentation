from src.dataset import LoveDADataset, get_transforms
from src import config
import torch
import numpy as np
from tqdm import tqdm

def check_dataset():
    dataset = LoveDADataset(mode='Train', transform=None)
    print(f"Dataset size: {len(dataset)}")
    
    unique_values = set()
    
    # Check first 100 masks
    for i in tqdm(range(min(100, len(dataset)))):
        _, mask, _ = dataset[i]
        unique_values.update(np.unique(mask.numpy()))
        
    print(f"Unique values in masks: {sorted(list(unique_values))}")

if __name__ == "__main__":
    check_dataset()
