#  Aldahoul 2021: ResNet50 CNN to extract features and three binary support vector machine (SVM)
# AlDahoul N, Karim HA, Tan MJT, Fermin JL (2021) Transfer learning and decision fusion for real time 
# distortion classification in laparoscopic videos. IEEE Access 9:115006–115018. ✅

# NOT USED BECAUSE TREATED VIDEO AS STREAM RATHER THAN FRAMES
# pre-trained ResNet50 CNN to extract spatial feature and five long short-term memory (LSTMs) 
# classifiers for time-series binary classification each LSTM was used for video-level classification into one distortion out of five distortions.
# AlDahoul N, Abdul Karim H, Ba Wazir AS et al (2021) Spatio-temporal deep learning model for distortion classification in laparoscopic video. F1000Research.

#  VGG16 CNN  The image was divided into two images including right image and left image. Both images were put at input of VGG16 CNN for feature map extraction to be combined in one feature vector. 
# A feature vector was put at the inputs of fully connected NN that have 4096 nodes in each of two hidden layers, two dropout layers, and two batch normalization layers. 
# The network produced five categories of distortions utilizing Adam optimizer and loss function of binary cross entropy. Furthermore, the optimal threshold was found using 
# downhill simplex algorithm to optimize the classification phase. Beghdadi A et al (2021) Real-time distortion classification in laparoscopic videos challenge. 2020.ieeeicip.org.


# The fourth baseline method was presented by third prize winners in the ICIP challenge 
#  The method used a deep learning model with multi-task scheme and 
# has a shared VGG16 CNN based block to extract features and five binary classifiers for five distortions. 
# The classifier includes 512 nodes in each of 
# two fully connected layers one node in the output layer connected to a sigmoid activation function. 
# The feature extraction block has frozen parameters and the five classifiers have fine-tuned parameters. The binary cross entropy loss function 
# for each classifier was accumulated to compose a total loss function. Beghdadi A et al (2021) Real-time distortion classification in laparoscopic videos challenge. 2020.ieeeicip.org. [Online]. 
# Available: https://drive.google.com/file/d/1QI4-8vzjlcq6tsBYzDv7LWDtN8PeTZCB/view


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

    
    
class VGG16DualEncoder(nn.Module):
    def __init__(self, num_classes=5, img_size=224):
        super(VGG16DualEncoder, self).__init__()
        # Load pre-trained VGG16 and remove classifier
        self.vgg16 = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        self.vgg16_features = nn.Sequential(*list(self.vgg16.features.children()))
        self.vgg16_avgpool = self.vgg16.avgpool
        self.vgg16_fc_in = self.vgg16.classifier[0].in_features  # 25088

        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(self.vgg16_fc_in * 2, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.BatchNorm1d(4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes),
            nn.Sigmoid()
        )

    def forward(self, x):
        # x shape: (batch_size, 3, H, W)
        # Split image into left and right halves
        left = x[..., :x.shape[-1] // 2]
        right = x[..., x.shape[-1] // 2:]

        # Extract features for both halves
        left_feat = self.vgg16_features(left)
        left_feat = self.vgg16_avgpool(left_feat)
        left_feat = left_feat.view(left_feat.size(0), -1)

        right_feat = self.vgg16_features(right)
        right_feat = self.vgg16_avgpool(right_feat)
        right_feat = right_feat.view(right_feat.size(0), -1)

        # Concatenate features
        combined_feat = torch.cat([left_feat, right_feat], dim=1)

        # Fully connected layers
        out = self.fc(combined_feat)
        return out
    
    def get_embed_dim(self):
        return self.vgg16_fc_in * 2