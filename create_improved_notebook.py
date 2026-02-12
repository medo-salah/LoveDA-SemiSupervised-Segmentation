import json
import os

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Semi-Supervised Segmentation on LoveDA\n",
    "\n",
    "## 1. Project Overview\n",
    "This notebook verifies the training pipeline for the LoveDA segmentation task. It integrates modular components from the `src` directory to simulate point-level supervision logic and train a U-Net model.\n",
    "\n",
    "### Objectives\n",
    "- Load and visualize the dataset with simulated point masks.\n",
    "- Train the U-Net model using Partial Cross-Entropy Loss.\n",
    "- Evaluate training performance (Loss Curves).\n",
    "- Visualize qualitative results on the validation set.\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "%load_ext autoreload\n",
    "%autoreload 2\n",
    "\n",
    "import torch\n",
    "import matplotlib.pyplot as plt\n",
    "import numpy as np\n",
    "from src import config\n",
    "from src.dataset import LoveDADataset, get_transforms, get_val_transforms\n",
    "from src.train import run_training\n",
    "from src.model import get_model\n",
    "\n",
    "# Check Device\n",
    "print(f\"Device: {config.DEVICE}\")\n",
    "if torch.cuda.is_available():\n",
    "    print(f\"GPU: {torch.cuda.get_device_name(0)}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Visualize Data & Point Supervision\n",
    "We visualize a sample image, its full ground truth mask (for reference), and the sparse point mask used for training."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "dataset = LoveDADataset(mode='Train', transform=get_transforms(config.IMAGE_SIZE), point_ratio=0.05)\n",
    "image, mask, point_mask = dataset[0]\n",
    "\n",
    "# Denormalize for visualization\n",
    "mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)\n",
    "std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)\n",
    "vis_img = image * std + mean\n",
    "vis_img = torch.clamp(vis_img, 0, 1)\n",
    "\n",
    "plt.figure(figsize=(15, 5))\n",
    "plt.subplot(1, 3, 1)\n",
    "plt.imshow(vis_img.permute(1, 2, 0))\n",
    "plt.title(\"Input Image\")\n",
    "plt.axis('off')\n",
    "\n",
    "plt.subplot(1, 3, 2)\n",
    "plt.imshow(mask, cmap='tab10', vmin=0, vmax=7)\n",
    "plt.title(\"Ground Truth Mask\")\n",
    "plt.axis('off')\n",
    "\n",
    "plt.subplot(1, 3, 3)\n",
    "plt.imshow(point_mask, cmap='gray')\n",
    "plt.title(\"Simulated Point Labels (Training Input)\")\n",
    "plt.axis('off')\n",
    "\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Training\n",
    "We execute the training loop using the `run_training` function from `src.train`. This handles the forward pass, loss calculation, and backpropagation."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "if __name__ == '__main__':\n",
    "    history, model, val_loader = run_training()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Performance Analysis\n",
    "Plotting the Training and Validation Loss curves to assess convergence."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.figure(figsize=(10, 5))\n",
    "plt.plot(history['train_loss'], label='Train Loss')\n",
    "plt.plot(history['val_loss'], label='Validation Loss')\n",
    "plt.title('Training Converge')\n",
    "plt.xlabel('Epochs')\n",
    "plt.ylabel('Loss')\n",
    "plt.legend()\n",
    "plt.grid(True)\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Qualitative Results\n",
    "Visualizing model predictions on the validation set to verify segmentation quality."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "model.eval()\n",
    "images, masks, _ = next(iter(val_loader))\n",
    "images = images.to(config.DEVICE)\n",
    "\n",
    "with torch.no_grad():\n",
    "    outputs = model(images)\n",
    "    preds = torch.argmax(outputs, dim=1).cpu()\n",
    "\n",
    "# Visualize first 2 samples in batch\n",
    "for i in range(min(2, len(images))):\n",
    "    img = images[i].cpu()\n",
    "    mask = masks[i].cpu()\n",
    "    pred = preds[i]\n",
    "    \n",
    "    # Denormalize\n",
    "    vis_img = img * std + mean\n",
    "    vis_img = torch.clamp(vis_img, 0, 1)\n",
    "    \n",
    "    plt.figure(figsize=(15, 5))\n",
    "    plt.subplot(1, 3, 1)\n",
    "    plt.imshow(vis_img.permute(1, 2, 0))\n",
    "    plt.title(f\"Validation Image {i+1}\")\n",
    "    plt.axis('off')\n",
    "\n",
    "    plt.subplot(1, 3, 2)\n",
    "    plt.imshow(mask, cmap='tab10', vmin=0, vmax=7)\n",
    "    plt.title(\"Ground Truth\")\n",
    "    plt.axis('off')\n",
    "\n",
    "    plt.subplot(1, 3, 3)\n",
    "    plt.imshow(pred, cmap='tab10', vmin=0, vmax=7)\n",
    "    plt.title(\"Model Prediction\")\n",
    "    plt.axis('off')\n",
    "\n",
    "    plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('c:/Users/Asus/projects_2026/Project/main.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=1)

print("Notebook generated successfully.")
