import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class ResNet(nn.Module):
    def __init__(self, img_size=224, num_classes=1000):
        super().__init__()
        self.resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1) #ResNet50_Weights.IMAGENET1K_V1
        
        # Save the in_features of the original FC layer before replacing it
        self.resnet_embed_dim = self.resnet.fc.in_features
        self.resnet.fc = nn.Identity()  # Replace the FC layer with Identity

        # 2-layer MLP after ResNet projection head
        self.mlp = nn.Sequential(
            nn.Linear(self.resnet_embed_dim, self.resnet_embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(self.resnet_embed_dim // 2, self.resnet_embed_dim // 3)
        )
        self.mlp_embed_dim = self.mlp[-1].out_features  # Update embed_dim to MLP output size
        print("Embed dim after MLP size:", self.mlp_embed_dim)

    def forward(self, x):
        x = self.resnet(x)  # Extract features
        x = self.mlp(x)     # Pass through 2-layer MLP
        return x
    
    def features_before_mlp(self, x):
        return self.resnet(x)

    def get_embed_dim(self):
        return self.mlp_embed_dim

    def get_resnet_embed_dim(self):
        return self.resnet_embed_dim