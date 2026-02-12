import os
import torch

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(os.path.dirname(BASE_DIR), 'LoveDA')

# Training Hyperparameters
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH_SIZE = 2  # Reduced for 4GB VRAM
NUM_WORKERS = 0 # Set to 0 for Windows to avoid multiprocess errors
LEARNING_RATE = 1e-4
EPOCHS = 20
IMAGE_SIZE = (256, 256) # Reduced size to fit memory
NUM_CLASSES = 8 # LoveDa has 8 classes (0-7)

# Point supervision
POINT_RATIO = 0.01  # 1% labeled points
IGNORE_INDEX = 255
