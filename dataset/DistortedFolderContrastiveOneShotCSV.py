from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
import os
import csv

class DistortedFolderContrastiveOneShotCSV(Dataset):
    """
    positive pairs: Images with the same distortion code, same distortion scene and farthest level.
    easy positive pairs: Images with the same distortion code and from the same scene but different distortion levels with nearest level.
    negative pairs: Images with a different distortion code and same distortion scene and farthest level.
    hard negative pairs: Images with a different distortion code and from the same scene and nearest level.

   - path: full or relative path to the image
    - scene: scene identifier string
    - label: expected to encode distortion and optionally level (e.g. "D9_3" or "01_3" or "blur_2").
                If no level can be parsed the level defaults to 0 and the whole label is used as distortion.
    Optional argument path_root can be supplied to resolve relative paths in the CSV.
    """
    def __init__(self, csv_file, img_size=224, root_dir=None):
        self.root_dir = root_dir
        self.img_size = img_size
        self.metadata = []

        with open(csv_file, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                raw_path = row.get('path')
                if raw_path is None:
                    # skip rows without a path
                    continue

                # Resolve relative paths against root_dir if provided
                if root_dir and not os.path.isabs(raw_path):
                    img_path = os.path.join(root_dir, raw_path)
                else:
                    img_path = raw_path
                img_path = os.path.expanduser(img_path)

                scene = row.get('scene', '').strip()

                label = (row.get('label') or '').strip()
                distortion = label
                level = int(row.get('level', None))

                self.metadata.append({
                    'path': img_path,
                    'scene': scene,
                    'distortion': distortion,
                    'level': level
                })

        # Recreate the same transform pipeline expected by the one-shot logic
        self.base_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        """
        Positive Pairs: Images with the same distortion code, same distortion scene and farthest level.
        Easy Positive Pairs: Images with the same distortion code and from the same scene but different distortion levels with nearest level.
        Negative Pairs: Images with a different distortion code and same distortion scene and farthest level.
        Hard Negative Pairs: Images with a different distortion code but from the same scene and nearest level.
        """ 
        # Get metadata for the anchor image
        anchor_meta = self.metadata[idx]
        anchor_img = Image.open(anchor_meta['path']).convert('RGB') 
        
        # Generate an easy positive pair (nearest level)
        positive_candidates = [
            meta for meta in self.metadata
            if meta['distortion'] == anchor_meta['distortion'] and 
            meta['scene'] == anchor_meta['scene']  and  
            meta ['level'] != anchor_meta['level']  # Same distortion and scene but different level
        ]
        if not positive_candidates:
            print("No easy positive candidates found for distortion:", anchor_meta['distortion'])
            return self.__getitem__((idx + 1) % len(self.metadata))
        easy_positive_meta = min(positive_candidates, key=lambda x: abs(x['level'] - anchor_meta['level']))
        easy_positive_img = Image.open(easy_positive_meta['path']).convert('RGB')
        easy_positive_view = self.base_transform(easy_positive_img)
        
        # Generate a positive pair (farthest level)
        positive_meta = max(positive_candidates, key=lambda x: abs(x['level'] - anchor_meta['level']))
        positive_img = Image.open(positive_meta['path']).convert('RGB')
        positive_view = self.base_transform(positive_img)
        
        # Generate a negative pair (farthest level)
        negative_candidates = [
            meta for meta in self.metadata
            if meta['distortion'] != anchor_meta['distortion'] and 
            meta['scene'] == anchor_meta['scene']  # Different distortion but same scene
        ]
        if not negative_candidates:
            print("No negative candidates found for distortion:", anchor_meta['distortion'])
            return self.__getitem__((idx + 1) % len(self.metadata)) 
        
        negative_meta = max(negative_candidates, key=lambda x: abs(x['level'] - anchor_meta['level']))
        negative_img = Image.open(negative_meta['path']).convert('RGB')
        negative_view = self.base_transform(negative_img)
        
        # Generate a hard negative pair (nearest level)
        hard_negative_meta = min(negative_candidates, key=lambda x: abs(x['level'] - anchor_meta['level']))
        hard_negative_img = Image.open(hard_negative_meta['path']).convert('RGB')
        hard_negative_view = self.base_transform(hard_negative_img)
        
        # Apply base transform to the anchor image
        anchor_view = self.base_transform(anchor_img)
        return (anchor_view, easy_positive_view), positive_view, negative_view, hard_negative_view