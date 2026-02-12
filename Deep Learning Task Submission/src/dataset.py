import os
from glob import glob
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
from . import config

class LoveDADataset(Dataset):
    def __init__(self, mode='Train', transform=None, point_ratio=0.01):
        """
        Args:
            mode (str): 'Train', 'Val', or 'Test'
            transform (albumentations.Compose): Augmentations
            point_ratio (float): Ratio of points to simulate labels for (if no real point annotations)
        """
        self.mode = mode
        self.transform = transform
        self.point_ratio = point_ratio
        
        self.image_paths = []
        self.mask_paths = []
        
        # Load Urban and Rural data
        for area in ['Urban', 'Rural']:
            img_dir = os.path.join(config.DATA_DIR, mode, area, 'images_png')
            mask_dir = os.path.join(config.DATA_DIR, mode, area, 'masks_png')
            
            if not os.path.exists(img_dir):
                print(f"Warning: Directory not found: {img_dir}")
                continue
                
            imgs = sorted(glob(os.path.join(img_dir, "*.png")))
            masks = sorted(glob(os.path.join(mask_dir, "*.png")))
            
            self.image_paths.extend(imgs)
            self.mask_paths.extend(masks)
            
        print(f"Loaded {len(self.image_paths)} images for {mode} set.")

    def __len__(self):
        return len(self.image_paths)

    def simulate_points(self, mask):
        """
        Simulate sparse point labels from a dense mask.
        Returns a mask where 1 = labeled pixel, 0 = unlabeled.
        """
        h, w = mask.shape
        point_mask = np.zeros_like(mask)

        # Total pixels
        total_pixels = h * w
        
        # If we really want random sparse points:
        num_points = int(total_pixels * self.point_ratio)
        if num_points == 0: num_points = 1
        
        # Randomly select indices
        # Flat indices
        indices = np.random.choice(total_pixels, num_points, replace=False)
        ys, xs = np.unravel_index(indices, (h, w))
        
        point_mask[ys, xs] = 1
        return point_mask

    def __getitem__(self, idx):
        # Load image
        img_path = self.image_paths[idx]
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # OpenCV loads BGR
        
        # Load mask
        mask_path = self.mask_paths[idx]
        valid_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED) # Load original values
        
        # For LoveDA, masks are likely already 0-6 or similar indices
        # Ensure it's single channel
        if len(valid_mask.shape) > 2:
            valid_mask = valid_mask[:, :, 0]
            
        # Apply transforms
        if self.transform:
            augmented = self.transform(image=image, mask=valid_mask)
            image = augmented['image']
            valid_mask = augmented['mask']
            
        # Simulate point mask AFTER transform (resize/crop) 
        # Note: If transform happens, the mask is resized.
        # It's better to generate points on the transformed mask to ensure alignment
        
        # valid_mask is now a Tensor if ToTensorV2 was used, convert back to numpy for point simulation logic if needed
        # Or better yet, do simulations before ToTensor if logic depends on numpy
        
        # Let's adjust: Generate points on numpy mask, then transform everything? 
        # No, resizing sparse points is tricky (interpolation). 
        # Better: Resize full mask, THEN sample points.
        
        if torch.is_tensor(valid_mask):
            np_mask = valid_mask.numpy()
        else:
            np_mask = valid_mask
            
        point_mask = self.simulate_points(np_mask)
        point_mask = torch.from_numpy(point_mask).float()
        
        if not torch.is_tensor(valid_mask):
             valid_mask = torch.from_numpy(valid_mask).long()
        else:
             valid_mask = valid_mask.long()

        return image, valid_mask, point_mask

def get_transforms(img_size=(512, 512)):
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.HorizontalFlip(p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])

def get_val_transforms(img_size=(512, 512)):
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2(),
    ])
