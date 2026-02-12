import segmentation_models_pytorch as smp
import torch.nn as nn

def get_model(num_classes=7, encoder='resnet34', weights='imagenet'):
    """
    Creates a UNet model using segmentation_models_pytorch
    """
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=weights,
        in_channels=3,
        classes=num_classes,
    )
    return model
