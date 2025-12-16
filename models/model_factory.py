from models.sotas import ViT, VGG16DualEncoder, InceptionResNetV2
from models.ResNet import ResNet

def get_model(config):
    model_type = config['model']['type']
    model_params = config['model'].get('params', {})

    if model_type == "ResNet":
        return ResNet(**model_params)
    elif model_type == "ViT":
        return ViT(**model_params)
    elif model_type == "VGGdualEncoder":
        return VGG16DualEncoder(**model_params)
    elif model_type == "InceptionResNetV2":
        return InceptionResNetV2(**model_params)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")