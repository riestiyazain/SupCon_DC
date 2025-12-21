#  Aldahoul 2021: ResNet50 CNN to extract features and three binary support vector machine (SVM)
# AlDahoul N, Karim HA, Tan MJT, Fermin JL (2021) Transfer learning and decision fusion for real time 
# distortion classification in laparoscopic videos. IEEE Access 9:115006–115018. ✅


# Aldahoul, 2025. Using ViT with 2 MLP layers and sigmoid for 5 classes. we pre-trained the ViT model on the ImageNet-21 k dataset and fine-tuned it on the ImageNet-2012 dataset for use in 
# transfer learning and representation of laparoscopic video frames. ✅
import torch
import torch.nn as nn
from torchvision.models.vision_transformer import vit_b_16
from torchvision.models.vision_transformer import ViT_B_16_Weights
from torchvision.models import vgg16, VGG16_Weights
import timm

class ViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, channels=3):
        self, super(ViT, self).__init__()
        self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1) # or ViT_B_16_Weights.IMAGENET1K_V1
        self.vit.heads = nn.Identity()  # Remove classification head
        self.vit_embed_dim = self.vit.hidden_dim
        
    def forward(self, x):
        # pass through Vision Transformer
        x = self.vit(x)
        return x

    def get_embed_dim(self):
        return self.vit_embed_dim
    
    
class InceptionResNetV2(nn.Module):
    def __init__(self, pretrained=True):
        super(InceptionResNetV2, self).__init__()
        self.inception_resnet_v2 = timm.create_model('inception_resnet_v2', pretrained=pretrained)
        self.inception_resnet_v2.classif = nn.Identity()  # Remove classification head
        self.embed_dim = self.inception_resnet_v2.num_features

    def forward(self, x):
        x = self.inception_resnet_v2(x)
        return x

    def get_embed_dim(self):
        return self.embed_dim
