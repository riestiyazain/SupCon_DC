import os
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
import pandas as pd

class DistortedCSVEvalDataset(Dataset):
    def __init__(self, csv_file, root_dir=None, img_size=224):
        self.data = pd.read_csv(csv_file)
        self.img_paths = self.data['path'].tolist()
        # Fix: Only join root_dir if provided and path is not absolute
        if root_dir is not None:
            self.img_paths = [
                os.path.join(root_dir, raw_path) if not os.path.isabs(raw_path) else raw_path
                for raw_path in self.img_paths
            ]
        self.labels = self.data['label'].tolist()
        self.label_names = sorted(set(self.labels))
        self.label_map = {name: idx for idx, name in enumerate(self.label_names)}
        self.labels_idx = [self.label_map[label] for label in self.labels]

        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.label_names_list = self.label_names

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        return self.transform(img), self.labels_idx[idx]
 