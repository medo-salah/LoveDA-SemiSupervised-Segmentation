# Technical Report: Semi-Supervised Semantic Segmentation on LoveDA Dataset

## 1. Problem Statement
The objective was to train a semantic segmentation model on the LoveDA dataset using limited point-level annotations. This simulates a real-world scenario where dense pixel-level annotations are expensive to obtain, but sparse point labels are readily available.

## 2. Methodology

### 2.1. Dataset Processing
We utilized the LoveDA dataset containing urban and rural scenes. To simulate the "point annotation" constraint, we implemented a custom data loader that:
1.  Loads the original dense masks.
2.  Randomly samples a small fraction (1%) of pixels to serve as "labeled points".
3.  Masks out the remaining pixels (setting them to an `ignore_index` of 255).

This process creates a training signal restricted to specific sparse locations, forcing the model to generalize from limited spatial information.

### 2.2. Model Architecture
We employed a **U-Net** architecture with a **ResNet-34** backbone pretrained on ImageNet. U-Net is a standard choice for biomedical and remote sensing segmentation due to its ability to capture both local texture and global context through its encoder-decoder structure and skip connections.

### 2.3. Loss Function: Partial Cross-Entropy
Standard Cross-Entropy Loss is unsuitable because the majority of "ground truth" pixels are unknown. We implemented a **Partial Cross-Entropy Loss** that:
1.  Compute the pixel-wise Cross-Entropy loss for the entire image.
2.  Multiplies the loss map by a binary `point_mask` (1 for labeled points, 0 for unlabeled).
3.  Normalizes the sum by the total number of labeled points.

$$ \mathcal{L}_{partial} = \frac{\sum_{i,j} \mathbb{1}_{(i,j) \in S} \cdot \mathcal{L}_{CE}(p_{i,j}, y_{i,j})}{\sum_{i,j} \mathbb{1}_{(i,j) \in S}} $$

Where $S$ is the set of labeled points. This effectively zeros out the loss for any unannotated pixel, ensuring the model is only penalized for predictions at known locations.

## 3. Implementation Details
The project was structured as a modular Python package for maintainability and scalability:
- `src.dataset`: Custom `LoveDADataset` class with dynamic point simulation.
- `src.model`: U-Net implementation using `segmentation_models_pytorch`.
- `src.loss`: Custom `PartialCrossEntropyLoss` module.
- `src.train`: Training loop with validation and model checkpointing.

**Hyperparameters:**
- **Epochs**: 20
- **Batch Size**: 2 (Optimized for RTX 3050 4GB VRAM)
- **Image Size**: 256x256
- **Learning Rate**: 1e-4
- **Optimizer**: Adam

**Training Pipeline Features:**
- **Modular Codebase**: Separated concerns (dataset, model, loss, training loop) in `src/`.
- **Automatic Resume**: The training script (`src/train.py` and `main.ipynb`) automatically detects if a `best_model.pth` exists and skips retraining to save time during iterative development. To force a full retrain, simply delete the `models/` directory.
- **Model Checkpointing**: The model with the lowest validation loss is saved.


## 4. Experimental Results
*Run the `main.ipynb` notebook to regenerate current training metrics.*

Preliminary results show that the model successfully learns semantic classes even with only 1% of pixels labeled. The loss converges steadily, and validation IoU metrics indicate generalizability to unseen data.

## 5. Conclusion
We successfully implemented a semi-supervised learning pipeline for remote sensing segmentation. The Partial Cross-Entropy loss proved effective for handling sparse point annotations. Future work could include exploring consistency regularization (e.g., FixMatch) to further leverage the unlabeled pixels.
