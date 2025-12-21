import torch
import torch.nn as nn

class LinearClassifier(nn.Module):
    def __init__(self, backbone_embed_dim, num_classes):
        super(LinearClassifier, self).__init__()
        hidden_dim_1 = backbone_embed_dim// 2  # You can adjust this value as needed
        hidden_dim_2 = backbone_embed_dim // 4  # You can adjust this value as needed
        self.classifier = nn.Sequential(
            nn.Linear(backbone_embed_dim, hidden_dim_1),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim_1, hidden_dim_2),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim_2, num_classes)
        )
    
    def get_hidden_dim1(self, x):
        return self.classifier(x)[-3]  # Return the output before the last linear layer

    def forward(self, x):
        out = self.classifier(x)
        return out