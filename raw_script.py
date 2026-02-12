# %% Cell 1
#pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# %% Cell 2
#pip install segmentation-models-pytorch


# %% Cell 3
#pip install albumentations opencv-python matplotlib seaborn pandas numpy scikit-learn tqdm pillow tensorboard

# %% Cell 4
#!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# %% Cell 5
import torch

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Version: {torch.version.cuda}")
    print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Optimize for limited VRAM (4GB)
    torch.cuda.empty_cache()
    # Enable TF32 for better performance on RTX 30 series
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
else:
    print("GPU not found, training will be slow.")


# %% Cell 6
#pip uninstall torch torchvision torchaudio -y

# %% Cell 7
#pip install torchvision

# %% Cell 8
import random
import numpy as np
import torch

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# %% Cell 9
import torchvision
print(torchvision.__version__)

# %% Cell 10
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

import matplotlib.pyplot as plt

# %% Cell 11
class PartialCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, predictions, targets, point_mask):
        """
        predictions: [B, C, H, W]
        targets: [B, H, W]
        point_mask: [B, H, W]  (1 = labeled, 0 = unlabeled)
        """

        # Log softmax for numerical stability
        log_probs = F.log_softmax(predictions, dim=1)

        # Pixel-wise loss
        loss = F.nll_loss(
            log_probs,
            targets,
            reduction='none',
            ignore_index=self.ignore_index
        )

        # Apply mask
        masked_loss = loss * point_mask

        # Normalize by number of labeled pixels
        total_points = point_mask.sum()

        if total_points == 0:
            return masked_loss.mean()

        return masked_loss.sum() / total_points


# %% Cell 12
# Fake predictions
pred = torch.randn(1, 5, 128, 128)

# Fake ground truth mask
target = torch.randint(0, 5, (1, 128, 128))

# Fake point mask (10% labeled)
point_mask = (torch.rand(1, 128, 128) > 0.9).float()

print("Labeled pixels:", point_mask.sum().item())


# %% Cell 13
criterion = PartialCrossEntropyLoss()

loss = criterion(pred, target, point_mask)
print("Loss:", loss.item())


# %% Cell 14
print("Prediction shape:", pred.shape)
print("Target shape:", target.shape)
print("Point mask shape:", point_mask.shape)


# %% Cell 15
def sample_points_from_mask(mask, num_points=100):
    """
    mask: numpy array (H, W)
    num_points: number of labeled pixels
    
    Returns:
        point_mask: numpy array (H, W) with 1 at labeled pixels
    """
    
    h, w = mask.shape
    point_mask = np.zeros((h, w), dtype=np.float32)

    # Get all valid pixel indices
    indices = np.argwhere(mask >= 0)

    # If mask has fewer pixels than required
    if len(indices) < num_points:
        num_points = len(indices)

    # Randomly choose points
    chosen = indices[np.random.choice(len(indices), num_points, replace=False)]

    for y, x in chosen:
        point_mask[y, x] = 1

    return point_mask


# %% Cell 16
mask = np.random.randint(0, 5, (128, 128))

point_mask = sample_points_from_mask(mask, num_points=200)

print("Number of labeled pixels:", point_mask.sum())


# %% Cell 17
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.title("Mask")
plt.imshow(mask)

plt.subplot(1,2,2)
plt.title("Point Mask")
plt.imshow(point_mask)

plt.show()


# %% Cell 18
plt.imshow(mask, alpha=0.7)
plt.imshow(point_mask, cmap='Reds', alpha=0.6)
plt.title("Points on Mask")
plt.show()


# %% Cell 19
point_mask_tensor = torch.tensor(point_mask).float()
print(point_mask_tensor.shape)


# %% Cell 20
from torch import nn
import torch.nn.functional as F

# Fake prediction
pred = torch.randn(1, 5, 128, 128)

target = torch.tensor(mask).long().unsqueeze(0)
point_mask_torch = point_mask_tensor.unsqueeze(0)

def partial_ce(predictions, targets, point_mask):
    log_probs = F.log_softmax(predictions, dim=1)
    loss = F.nll_loss(log_probs, targets, reduction='none')
    masked_loss = loss * point_mask
    return masked_loss.sum() / point_mask.sum()

loss = partial_ce(pred, target, point_mask_torch)
print("Loss:", loss.item())


# %% Cell 21
#!pip install torchvision albumentations segmentation-models-pytorch

# %% Cell 22
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np
import random
import matplotlib.pyplot as plt


# %% Cell 23
def simulate_point_labels(mask, point_ratio=0.01):
    """
    mask: tensor [H, W]
    point_ratio: percentage of pixels to keep as labeled points
    """
    H, W = mask.shape
    total_pixels = H * W
    num_points = int(total_pixels * point_ratio)

    point_mask = torch.zeros_like(mask).float()

    indices = torch.randperm(total_pixels)[:num_points]

    for idx in indices:
        y = idx // W
        x = idx % W
        point_mask[y, x] = 1.0

    return point_mask


# %% Cell 24
class PointSegmentationDataset(Dataset):
    def __init__(self, base_dataset, point_ratio=0.01):
        self.base_dataset = base_dataset
        self.point_ratio = point_ratio

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, mask = self.base_dataset[idx]

        # Convert mask to tensor if needed
        if not torch.is_tensor(mask):
            mask = torch.tensor(np.array(mask), dtype=torch.long)
            mask = mask - 1
            mask = torch.clamp(mask, min=0)
        point_mask = simulate_point_labels(mask, self.point_ratio)

        return image, mask, point_mask


# %% Cell 25
transform_img = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor()
])

transform_mask = transforms.Compose([
    transforms.Resize((128,128))
])

dataset = datasets.OxfordIIITPet(
    root="data",
    download=True,
    target_types="segmentation",
    transform=transform_img,
    target_transform=transform_mask
)

point_dataset = PointSegmentationDataset(dataset, point_ratio=0.01)

loader = DataLoader(point_dataset, batch_size=2, shuffle=True)


# %% Cell 26
images, masks, point_masks = next(iter(loader))

plt.figure(figsize=(12,4))

plt.subplot(1,3,1)
plt.imshow(images[0].permute(1,2,0))
plt.title("Image")

plt.subplot(1,3,2)
plt.imshow(masks[0])
plt.title("Full Mask")

plt.subplot(1,3,3)
plt.imshow(point_masks[0])
plt.title("Point Mask")

plt.show()


# %% Cell 27
import segmentation_models_pytorch as smp
import torch.optim as optim
from tqdm import tqdm


# %% Cell 28
NUM_CLASSES = 3   # Oxford Pet has 3 segmentation classes

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

print("Model loaded on:", device)


# %% Cell 29
criterion = PartialCrossEntropyLoss(ignore_index=255)

optimizer = optim.Adam(model.parameters(), lr=1e-4)

# %% Cell 30
def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0

    for images, masks, point_masks in tqdm(loader):
        images = images.to(device)
        masks = masks.to(device)
        point_masks = point_masks.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, masks, point_masks)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# %% Cell 31
EPOCHS = 3

for epoch in range(EPOCHS):
    loss = train_one_epoch(model, loader, optimizer, criterion)
    print(f"Epoch {epoch+1}, Loss: {loss:.4f}")


# %% Cell 32
#Step 5

# %% Cell 33
from torch.utils.data import random_split

dataset_size = len(point_dataset)
train_size = int(0.8 * dataset_size)
val_size = dataset_size - train_size

train_dataset, val_dataset = random_split(point_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False)

print("Train size:", len(train_dataset))
print("Validation size:", len(val_dataset))


# %% Cell 34
def compute_iou(preds, masks, num_classes=3):
    preds = torch.argmax(preds, dim=1)

    ious = []

    for cls in range(num_classes):
        pred_inds = (preds == cls)
        target_inds = (masks == cls)

        intersection = (pred_inds & target_inds).sum().item()
        union = (pred_inds | target_inds).sum().item()

        if union == 0:
            continue

        ious.append(intersection / union)

    if len(ious) == 0:
        return 0.0

    return sum(ious) / len(ious)


# %% Cell 35
def validate(model, loader):
    model.eval()
    total_iou = 0

    with torch.no_grad():
        for images, masks, _ in loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            iou = compute_iou(outputs, masks)

            total_iou += iou

    return total_iou / len(loader)


# %% Cell 36
EPOCHS = 5

for epoch in range(EPOCHS):
    train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
    val_iou = validate(model, val_loader)

    print(f"Epoch {epoch+1}")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Validation IoU: {val_iou:.4f}")


# %% Cell 37
def visualize_predictions(model, loader):
    model.eval()
    images, masks, _ = next(iter(loader))

    images = images.to(device)

    with torch.no_grad():
        outputs = model(images)

    preds = torch.argmax(outputs, dim=1).cpu()

    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.imshow(images[0].cpu().permute(1,2,0))
    plt.title("Image")

    plt.subplot(1,3,2)
    plt.imshow(masks[0])
    plt.title("Ground Truth")

    plt.subplot(1,3,3)
    plt.imshow(preds[0])
    plt.title("Prediction")

    plt.show()


# %% Cell 38
visualize_predictions(model, val_loader)


# %% Cell 39
import os

def get_paths(data_dir):
    image_paths = []
    mask_paths = []
    for area in ['Urban', 'Rural']:
        img_dir = os.path.join(data_dir, area, 'images_png')
        mask_dir = os.path.join(data_dir, area, 'masks_png')
        
        imgs = sorted([os.path.join(img_dir, f) for f in os.listdir(img_dir) if f.endswith('.png')])
        masks = sorted([os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.endswith('.png')])
        
        image_paths.extend(imgs)
        mask_paths.extend(masks)
    
    return image_paths, mask_paths

# Example usage:
train_images, train_masks = get_paths('LoveDA/Train')
val_images, val_masks = get_paths('LoveDA/Val')

print(f"Train images: {len(train_images)}, Train masks: {len(train_masks)}")
print(f"Val images: {len(val_images)}, Val masks: {len(val_masks)}")

# %% Cell 40
import os
import cv2
import torch
from torch.utils.data import Dataset
import numpy as np

class LoveDADataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, point_ratio=0.01):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.point_ratio = point_ratio

    def simulate_points(self, mask):
        h, w = mask.shape
        point_mask = np.zeros_like(mask)

        num_points = int(h * w * self.point_ratio)
        ys = np.random.randint(0, h, num_points)
        xs = np.random.randint(0, w, num_points)

        point_mask[ys, xs] = 1
        return point_mask

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = cv2.imread(self.image_paths[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(self.mask_paths[idx], 0)

        image = image.astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))

        point_mask = self.simulate_points(mask)

        image = torch.tensor(image, dtype=torch.float32)
        mask = torch.tensor(mask, dtype=torch.long)
        point_mask = torch.tensor(point_mask, dtype=torch.float32)

        return image, mask, point_mask


# %% Cell 41
from torch.utils.data import DataLoader

train_dataset = LoveDADataset(train_images, train_masks, point_ratio=0.01)
val_dataset = LoveDADataset(val_images, val_masks, point_ratio=0.01)

train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=0)
val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)

print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")


# %% Cell 42
import torchvision.transforms as T

transform = T.Compose([
    T.Resize((256, 256)),  # reduce size to fit memory
    T.ToTensor(),
])

torch.cuda.empty_cache()


# %% Cell 43
def train_model(model, train_loader, val_loader, optimizer, criterion, device, epochs=5):
    train_losses = []
    val_ious = []

    for epoch in range(epochs):
        model.train()
        running_loss = 0
        for images, masks, point_masks in train_loader:
            images, masks, point_masks = images.to(device), masks.to(device), point_masks.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks, point_masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            # Clear cache inside loop if needed
            if device.type == 'cuda':
                torch.cuda.empty_cache()

        val_iou = validate(model, val_loader, device)
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val IoU: {val_iou:.4f}")

        train_losses.append(avg_loss)
        val_ious.append(val_iou)

    return train_losses, val_ious


# %% Cell 44
train_losses, val_ious = train_model(model, train_loader, val_loader, optimizer, criterion, device, epochs=5)


# %% Cell 45
print(torch.max(masks), torch.min(masks))


# %% Cell 46
import psutil
print(f"Available RAM: {psutil.virtual_memory().available / 1024**3:.2f} GB")

# %% Cell 47
import os
from glob import glob

# ----------------------------
# Paths to LoveDA images and masks
# ----------------------------
base_path = "LoveDA"

# Training images & masks
train_image_paths = sorted(glob(os.path.join(base_path, "Train", "*", "images_png", "*.png")))
train_mask_paths  = sorted(glob(os.path.join(base_path, "Train", "*", "masks_png", "*.png")))

# Validation images & masks
val_image_paths = sorted(glob(os.path.join(base_path, "Val", "*", "images_png", "*.png")))
val_mask_paths  = sorted(glob(os.path.join(base_path, "Val", "*", "masks_png", "*.png")))

print(f"Training images: {len(train_image_paths)}, masks: {len(train_mask_paths)}")
print(f"Validation images: {len(val_image_paths)}, masks: {len(val_mask_paths)}")


# %% Cell 48
# ----------------------------
# LoveDA Segmentation Setup
# ----------------------------
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from glob import glob

# ----------------------------
# Dataset
# ----------------------------
class LoveDADataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None, mask_transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.mask_transform = mask_transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        mask = Image.open(self.mask_paths[idx])

        if self.transform:
            img = self.transform(img)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        # ensure mask is long tensor for loss
        mask = torch.squeeze(mask).long()
        point_mask = torch.ones_like(mask)  # all ones
        return img, mask, point_mask

# ----------------------------
# Transforms
# ----------------------------
img_transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

mask_transform = transforms.Compose([
    transforms.Resize((128, 128), interpolation=transforms.InterpolationMode.NEAREST),
    transforms.ToTensor()
])

# ----------------------------
# Paths to images/masks
# ----------------------------
train_image_paths = glob(os.path.join("LoveDA/Train/Urban/images_png", "*.png"))
train_image_paths += glob(os.path.join("LoveDA/Train/Rural/images_png", "*.png"))

train_mask_paths = glob(os.path.join("LoveDA/Train/Urban/masks_png", "*.png"))
train_mask_paths += glob(os.path.join("LoveDA/Train/Rural/masks_png", "*.png"))

val_image_paths = glob(os.path.join("LoveDA/Val/Urban/images_png", "*.png"))
val_image_paths += glob(os.path.join("LoveDA/Val/Rural/images_png", "*.png"))

val_mask_paths = glob(os.path.join("LoveDA/Val/Urban/masks_png", "*.png"))
val_mask_paths += glob(os.path.join("LoveDA/Val/Rural/masks_png", "*.png"))

# ----------------------------
# Datasets & DataLoaders
# ----------------------------
train_dataset = LoveDADataset(train_image_paths, train_mask_paths,
                              transform=img_transform, mask_transform=mask_transform)
val_dataset = LoveDADataset(val_image_paths, val_mask_paths,
                            transform=img_transform, mask_transform=mask_transform)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)

# ----------------------------
# Determine number of classes
# ----------------------------
num_classes = 0
for _, mask, _ in train_loader:
    num_classes = max(num_classes, mask.max().item())
num_classes += 1
print("Detected max class in masks:", num_classes)

# ----------------------------
# Simple U-Net model
# ----------------------------
class UNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        )
        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, num_classes, 1)
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = UNet(num_classes=num_classes).to(device)

# ----------------------------
# Partial Cross-Entropy Loss
# ----------------------------
class PartialCrossEntropyLoss(nn.Module):
    def __init__(self, ignore_index=255):
        super().__init__()
        self.ignore_index = ignore_index

    def forward(self, predictions, targets, point_mask):
        log_probs = F.log_softmax(predictions, dim=1)
        loss = F.nll_loss(
            log_probs,
            targets,
            reduction='none',
            ignore_index=self.ignore_index
        )
        masked_loss = loss * point_mask
        return masked_loss.sum() / (point_mask.sum() + 1e-8)

criterion = PartialCrossEntropyLoss(ignore_index=255)

# ----------------------------
# Optimizer
# ----------------------------
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ----------------------------
# Training Loop
# ----------------------------
from torch.cuda.amp import GradScaler, autocast

EPOCHS = 5
train_losses = []
val_ious = []

scaler = GradScaler()  # fixed: no device_type

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    for images, masks, point_masks in tqdm(train_loader):
        images, masks, point_masks = images.to(device), masks.to(device), point_masks.to(device)

        optimizer.zero_grad()
        with autocast():  # mixed precision
            outputs = model(images)
            # make output same size as mask
            outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear', align_corners=False)
            loss = criterion(outputs, masks, point_masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # ----------------------------
    # Validation IoU
    # ----------------------------
    model.eval()
    iou_total = 0.0
    with torch.no_grad():
        for images, masks, point_masks in val_loader:
            images, masks, point_masks = images.to(device), masks.to(device), point_masks.to(device)
            outputs = model(images)
            outputs = F.interpolate(outputs, size=masks.shape[1:], mode='bilinear', align_corners=False)
            preds = outputs.argmax(dim=1)

            intersection = ((preds == masks) & (masks != 255)).float().sum((1,2))
            union = ((preds != 255) | (masks != 255)).float().sum((1,2))
            iou = (intersection + 1e-8) / (union + 1e-8)
            iou_total += iou.mean().item()

    val_iou = iou_total / len(val_loader)
    val_ious.append(val_iou)

    print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val IoU: {val_iou:.4f}")

# ----------------------------
# Plotting Loss & IoU
# ----------------------------
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(train_losses, label='Train Loss')
plt.xlabel("Epochs"); plt.ylabel("Loss"); plt.legend()
plt.subplot(1,2,2)
plt.plot(val_ious, label='Validation IoU', color='orange')
plt.xlabel("Epochs"); plt.ylabel("IoU"); plt.legend()
plt.show()


# %% Cell 49
import os
from glob import glob

# Train paths
train_image_paths = glob(os.path.join("LoveDA/Train/Urban/images_png", "*.png"))
train_image_paths += glob(os.path.join("LoveDA/Train/Rural/images_png", "*.png"))

train_mask_paths = glob(os.path.join("LoveDA/Train/Urban/masks_png", "*.png"))
train_mask_paths += glob(os.path.join("LoveDA/Train/Rural/masks_png", "*.png"))

# Validation paths
val_image_paths = glob(os.path.join("LoveDA/Val/Urban/images_png", "*.png"))
val_image_paths += glob(os.path.join("LoveDA/Val/Rural/images_png", "*.png"))

val_mask_paths = glob(os.path.join("LoveDA/Val/Urban/masks_png", "*.png"))
val_mask_paths += glob(os.path.join("LoveDA/Val/Rural/masks_png", "*.png"))



# %% Cell 50
import numpy as np

unique_values = set()
for _, mask, _ in train_loader:
    unique_values.update(mask.unique().cpu().numpy().tolist())

print("Unique mask values:", unique_values)


# %% Cell 51
import matplotlib.pyplot as plt

img, mask, _ = train_dataset[0]

plt.imshow(mask.numpy())
plt.title("Mask example")
plt.colorbar()
plt.show()


