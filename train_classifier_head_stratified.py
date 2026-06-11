import os
import random
import numpy as np
import torch
import argparse
from tqdm import tqdm
import pandas as pd
from torch.utils.data import DataLoader
from torch import nn
from dataset.DistortedFolderEvalDataset import DistortedCSVEvalDataset
from models.model_factory import get_model
from models.LinearClassifier import LinearClassifier
from torch.optim.lr_scheduler import StepLR

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train( model_name,
    train_csv,
    val_csv,
    img_size=224,
    batch_size=64,
    num_epochs=10,
    lr=1e-3,
    device='cuda',
    load_contrastive=True,
    freeze_backbone=True,
    root_dir=None,
    model_path=None,
    ):
    
    train_dataset = DistortedCSVEvalDataset(csv_file=train_csv, root_dir=root_dir, img_size=img_size)
    val_dataset = DistortedCSVEvalDataset(csv_file=val_csv, root_dir=root_dir, img_size=img_size)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=10, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=10, pin_memory=True)
    num_classes = len(train_dataset.label_names_list) # for PVD4RCV, this should be harcoded to 8 due to imbalanced scene distribution in kfold splits


    # 2. Load backbone and freeze it when loading contrastive weights is true
    config = {"model": {"type": model_name, "params": {}}}
    backbone = get_model(config)
    if load_contrastive:
        checkpoint = torch.load(model_path, map_location=device, weights_only=True)
        if "model" in checkpoint:
            backbone.load_state_dict(checkpoint["model"])
        else:
            backbone.load_state_dict(checkpoint)
        backbone = backbone.to(device)
        print(f"Loaded contrastive pretrained weights from {model_path}")
    else:
        # load standard pretrained weights
        backbone = backbone.to(device)
        print(f"Using standard pretrained weights")
        
    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False
        backbone.eval()
        print("Backbone frozen for training classifier head.")
    else:
        print("Backbone unfrozen for training classifier head.")
        
    # 3. Add classifier head
    if model_name.startswith("ResNet"):
        embed_dim = backbone.resnet_embed_dim if hasattr(backbone, "resnet_embed_dim") else backbone.resnet.fc.in_features
    else:
         embed_dim = backbone.get_embed_dim()
    # num_classes = 9 # pvd4rcv has 9 distortion types, imbalanced scene for kfold splitting
    classifier = LinearClassifier(embed_dim, num_classes).to(device)
    print("model created with {} classes".format(num_classes))
    num_params = sum(p.numel() for p in classifier.parameters())
    print(f"Number of classifier head parameters: {num_params}")
    num_params = sum(p.numel() for p in backbone.parameters())
    print(f"Number of backbone parameters: {num_params}")
    
    # 4. Optimizer and loss
    optimizer = torch.optim.Adam(classifier.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scheduler = StepLR(optimizer, step_size=25, gamma=0.9)  # Decay LR 

    # 5. Training loop with validation
    best_val_acc = 0.0
    best_classifier = classifier.state_dict()
    best_backbone = backbone.state_dict() if not freeze_backbone else None
    for epoch in range(num_epochs):
        classifier.train()
        if not freeze_backbone:
            backbone.train()
        running_loss = 0.0
        correct = 0
        total = 0
        current_lr = optimizer.param_groups[0]['lr']
        for imgs, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} LR: {current_lr:.6f}"):
            imgs, labels = imgs.to(device), labels.to(device)
            with torch.no_grad():
                if model_name.startswith("ResNet"):
                    feats = backbone.features_before_mlp(imgs)
                else:
                    feats = backbone(imgs)
            outputs = classifier(feats)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * imgs.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)

        avg_loss = running_loss / total
        acc = correct / total
        print(f"Epoch {epoch+1}: Loss={avg_loss:.4f}, Acc={acc:.4f}")
        
        scheduler.step()

        # Validation
        classifier.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for imgs, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Val]"):
                imgs, labels = imgs.to(device), labels.to(device)
                if model_name.startswith("ResNet"):
                    feats = backbone.features_before_mlp(imgs)
                else:
                    feats = backbone(imgs)
                outputs = classifier(feats)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                _, predicted = outputs.max(1)
                val_correct += predicted.eq(labels).sum().item()
                val_total += labels.size(0)
        val_avg_loss = val_loss / val_total
        val_acc = val_correct / val_total
        
        print(f"Epoch {epoch+1}: Val Loss={val_avg_loss:.4f}, Val Acc={val_acc:.4f}")

        # Best model checkpointing
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_classifier = classifier.state_dict()
            if not freeze_backbone:
                best_backbone = backbone.state_dict()       
            
    return best_val_acc, best_classifier, best_backbone

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train classifier head with stratified splits")
    parser.add_argument("--csv_dir", type=str, help="Directory containing stratified CSV splits", required=True)
    parser.add_argument("--n_split", type=int, default=5, help="Number of stratified splits")
    parser.add_argument("--model_name", type=str, help="Backbone model name", required=False, default="ResNet")
    parser.add_argument("--model_path", type=str, help="Path to the pretrained backbone model", required=False)
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for classifier head")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use for training")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=40, help="Number of epochs for training")
    parser.add_argument("--img_size", type=int, default=224, help="Image size for training")
    parser.add_argument("--output_dir", type=str, default="stratified_training_results", help="Directory to save results")
    parser.add_argument("--load_contrastive", action='store_true', help="Whether to load contrastive pretrained weights")
    parser.add_argument("--freeze_backbone", action='store_true', help="Whether to freeze backbone during training")
    parser.add_argument("--root_dir", type=str, default=None, help="Root directory for resolving relative image paths in CSV")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    validation_accuracies = []
    for i in range(args.n_split):
        print(f"Starting fold {i+1}/{args.n_split}")
        train_csv = args.csv_dir + f"/train_fold_{i+1}.csv"
        val_csv = args.csv_dir + f"/val_fold_{i+1}.csv"
        best_acc, best_classifier, best_backbone = train(
            model_name=args.model_name,
            model_path=args.model_path,
            train_csv=train_csv,
            val_csv=val_csv,
            img_size=args.img_size,
            batch_size=args.batch_size,
            num_epochs=args.num_epochs,
            lr=args.lr,
            device=args.device,
            load_contrastive=args.load_contrastive,
            freeze_backbone=args.freeze_backbone,
            root_dir=args.root_dir
        )
        validation_accuracies.append(best_acc)
        print(f"Fold {i+1}: Best Validation Accuracy: {best_acc:.4f}")
        os.makedirs(f"{args.output_dir}/fold_{i+1}", exist_ok=True)
        torch.save(best_classifier, f"{args.output_dir}/fold_{i+1}/best_classifier.pth")
        if not args.freeze_backbone:
            torch.save(best_backbone, f"{args.output_dir}/fold_{i+1}/best_backbone.pth")

        stats_df = pd.DataFrame({'fold': list(range(1, len(validation_accuracies) + 1)), 'val_accuracy': validation_accuracies})
        stats_df.to_csv(f"{args.output_dir}/validation_stats.csv", index=False)