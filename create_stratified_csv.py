import pandas as pd
import os
import argparse
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from itertools import combinations

def create_split_csvs(src_dir, allowed_codes, n_splits=5, output_dir="splits", n_shots=3, dataset_name='kadid10k'):
    src_dir = Path(src_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    rows = []
    rows_test = []
    if dataset_name == 'kadid10k':
        # Gather images and metadata
        images = [
            f for f in src_dir.glob("*.png")
            if not f.name.startswith('.')
            and len(f.name.split('_')) > 1
            and f.name.split('_')[1] in allowed_codes
        ]
        for img_path in images:
            fname = img_path.name
            scene = fname.split("_")[0]
            distortion_code = fname.split("_")[1]
            label = distortion_code  # or use DISTORTION_MAP[distortion_code]
            distortion_level = fname.split("_")[2].split(".png")[0]
            rows.append({"path": str(img_path), "scene": scene, "label": label, "level": distortion_level})
    elif dataset_name == 'vsquad':
        scene_groups = {}
        selected_order = ["Bus_by_night", "Outside_Bank", "Railway_Platform"] # these scenes contain all distortion types
        for subfolder in src_dir.iterdir():
            distortion_folders = [f for f in subfolder.iterdir() if f.is_dir()]
            for distortion_folder in distortion_folders:
                images = [f for f in distortion_folder.glob("*.jpg") if not f.name.startswith('.')]
                for img_path in images:
                    scene = img_path.stem.split("_D")[0]  # Extract scene from filename
                    scene_groups.setdefault(scene, []).append(img_path)
                    frame = img_path.stem.split(".jpg")[0].split("_")[-1]
                    level = int(img_path.stem.split("_D")[1].split("_")[1])
                    if scene in selected_order:
                        rows.append({"path": str(img_path), "scene": scene, "label": distortion_folder.name, "frame": frame, "level": level})
                    else:
                        rows_test.append({"path": str(img_path), "scene": scene, "label": distortion_folder.name, "frame": frame, "level": level})
        if not rows:
            raise ValueError(f"No selected scenes found in source directory. Expected one of: {selected_order}")
        
        df_test = pd.DataFrame(rows_test)
        df_test.to_csv(output_dir / "test_split.csv", index=False)
    
    elif dataset_name == 'lvq':
        scene_groups = {}
        distortion_folders = [f for f in src_dir.iterdir() if f.is_dir()]
        for distortion_folder in distortion_folders:
            images = [f for f in distortion_folder.glob("*.jpg") if not f.name.startswith('.')]
            for img_path in images:
                scene = img_path.stem.split("_")[0]  # Extract scene from filename
                scene_groups.setdefault(scene, []).append(img_path)
                frame = img_path.stem.split(".jpg")[0].split("_")[-1]
                level = int(img_path.stem.split("_")[1])
                rows.append({"path": str(img_path), "scene": scene, "label": distortion_folder.name, "frame": frame, "level": level})
                    
    elif dataset_name == 'csiq':
        scene_groups = {}
        distortion_folders = [f for f in src_dir.iterdir() if f.is_dir() if f.name in allowed_codes]
        for distortion_folder in distortion_folders:
            images = [f for f in distortion_folder.glob("*.png") if not f.name.startswith('.')]
            for img_path in images:
                fname = img_path.name
                scene = fname.split(".")[0]
                scene_groups.setdefault(scene, []).append(img_path)
                label = distortion_folder.name
                level = int(fname.split(".")[-2])
                rows.append({"path": str(img_path), "scene": scene, "label": label, "level": level})
    
    elif dataset_name == 'tid2013':
        scene_groups = {}
        for image_file in src_dir.glob("*.bmp"):
            fname = image_file.name
            label = fname.split("_")[1]
            if label in allowed_codes:
                scene = fname.split("_")[0].capitalize()
                scene_groups.setdefault(scene, []).append(image_file)
                level = int(fname.split("_")[-1].split(".bmp")[0])
                rows.append({"path": str(image_file), "scene": scene, "label": label, "level": level})
    
    elif dataset_name == 'pvd4rcv':
        scene_groups = {}
        distortion_folders = [f for f in src_dir.iterdir() if f.is_dir()]
        for distortion_folder in distortion_folders:
            images = [f for f in distortion_folder.glob("*.jpg") if not f.name.startswith('.')]
            for img_path in images:
                fname = img_path.name
                scene = fname.split("_D")[0]  # Extract scene from filename
                scene_groups.setdefault(scene, []).append(img_path)
                label = distortion_folder.name
                frame = img_path.stem.split(".jpg")[0].split("_")[-1]
                level = int(img_path.stem.split("_D")[1].split("_")[1])
                rows.append({"path": str(img_path), "scene": scene, "label": label, "level": level})
        
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    df = pd.DataFrame(rows)
    scenes = df['scene'].unique()
    scene_labels = [df[df['scene'] == s]['label'].iloc[0] for s in scenes]

    if n_shots is None:
        # for full shots splits
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for fold, (train_idx, val_idx) in enumerate(skf.split(scenes, scene_labels)):
            train_scenes = scenes[train_idx]
            val_scenes = scenes[val_idx]
            train_df = df[df['scene'].isin(train_scenes)]
            val_df = df[df['scene'].isin(val_scenes)]
            train_df.to_csv(output_dir / f"train_fold_{fold+1}.csv", index=False)
            val_df.to_csv(output_dir / f"val_fold_{fold+1}.csv", index=False)
            print(f"Fold {fold+1}: {len(train_df)} train, {len(val_df)} val samples")
    else:
        # n-shot splits: train on every combinations of n_shots scenes, validate on the rest
        scenes_list = list(scenes)
        if len(scenes_list) < n_shots:
            raise ValueError(f"Need at least {n_shots} unique scenes for n-shot splits, got {len(scenes_list)}")

        combos = [tuple(scenes_list[i:i+n_shots]) for i in range(len(scenes_list) - n_shots + 1)]
        # Optionally limit number of splits using n_splits
        if n_splits and 0 < n_splits < len(combos):
            combos = combos[:n_splits]
         
        print(len(combos), "total n-shot combinations")

        for i, train_scenes in enumerate(combos):
            train_df = df[df['scene'].isin(train_scenes)]
            val_df = df[~df['scene'].isin(train_scenes)]
            train_df.to_csv(output_dir / f"train_fold_{i+1}.csv", index=False)
            val_df.to_csv(output_dir / f"val_fold_{i+1}.csv", index=False)
            print(f"Split {i+1}: train scenes {train_scenes} -> {len(train_df)} train, {len(val_df)} val samples")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create stratified train/val splits")
    parser.add_argument("--src_dir", type=str, help="Source directory containing images")
    parser.add_argument("--allowed_codes", type=str, nargs='+', help="List of allowed distortion codes", default=['01', '11', '09', '10'])
    parser.add_argument("--n_splits", type=int, default=5, help="Number of splits for cross-validation")
    parser.add_argument("--output_dir", type=str, default="splits", help="Directory to save split CSVs")
    parser.add_argument("--n_shots", type=int, default=None, help="Number of shots for each split")
    parser.add_argument("--dataset_name", type=str, default="kadid10k", help="Name of the dataset")
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    create_split_csvs(args.src_dir, allowed_codes=args.allowed_codes, 
                      n_splits=args.n_splits, output_dir=args.output_dir, n_shots=args.n_shots, dataset_name=args.dataset_name)