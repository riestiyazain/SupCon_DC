import os
import random
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torch.utils.tensorboard import SummaryWriter

from dataset.DistortedFolderContrastiveOneShotCSV import DistortedFolderContrastiveOneShotCSV
from dataset.DistortedFolderContrastivePairDatasetCSV import DistortedFolderContrastivePairDatasetCSV
import argparse
from utils import load_config, set_seed, set_scheduler, unpack_contrastive_batch
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
from models.ContrastiveHead import ContrastiveHead
from losses.NTXent4pLoss import NTXent_4p_loss
from models.model_factory import get_model
import pandas as pd
import os
import copy as _copy

set_seed(69)  # Set a fixed seed for reproducibility

    
def validate(model, projector, val_loader, device, temperature=0.5):
    model.eval()
    projector.eval()
    total_loss = 0

    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            z_anchor, z_easy_positive, z_positive, z_negative, z_hard_negative = unpack_contrastive_batch(batch, model, projector, device)
            # Compute loss
            loss = NTXent_4p_loss(
                z_anchor, z_easy_positive, z_positive, z_negative, z_hard_negative, temperature
            )
            total_loss += loss.item()

    avg_loss = total_loss / len(val_loader)
    return avg_loss


def train(config):
    device = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    # Load the training dataset
    if config.get('n_shots') == 1:
        print("Using One-Shot Contrastive Dataset")
        train_dataset = DistortedFolderContrastiveOneShotCSV(
            root_dir=config['img_dir'] if 'img_dir' in config else None,
            img_size=config['img_size'],
            csv_file=config['train_csv']
        )
        val_dataset = DistortedFolderContrastiveOneShotCSV(
            root_dir=config['img_dir'] if 'img_dir' in config else None,
            img_size=config['img_size'],
            csv_file=config['val_csv']
        )
    else:
        
        train_dataset = DistortedFolderContrastivePairDatasetCSV(
            root_dir=config['img_dir'] if 'img_dir' in config else None,
            img_size=config['img_size'],
            csv_file=config['train_csv']
        )

        # Load the validation dataset
        val_dataset = DistortedFolderContrastivePairDatasetCSV(
            root_dir=config['img_dir']  if 'img_dir' in config else None,
            img_size=config['img_size'],
            csv_file=config['val_csv']
        )
    
    if config.get('test_mode', False):
        subset_size = config.get('subset_size', 1000)  # Default to 1000 if not specified
        train_indices = random.sample(range(len(train_dataset)), min(subset_size, len(train_dataset)))
        val_indices = random.sample(range(len(val_dataset)), min(subset_size//5, len(val_dataset)))

        train_dataset = Subset(train_dataset, train_indices)
        val_dataset = Subset(val_dataset, val_indices)

        print(f"Test mode enabled. Using {len(train_dataset)} training samples and {len(val_dataset)} validation samples.")

    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=4, pin_memory=True)

    # Dynamically select the model
    model = get_model(config)
    model = model.to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Number of model parameters: {num_params}")


    # Initialize the projector
    embed_dim = model.get_embed_dim()
    projector = ContrastiveHead(embed_dim).to(device)
    
    optimizer = torch.optim.Adam(list(model.parameters()) + list(projector.parameters()), lr=config['lr'])
    writer = SummaryWriter(log_dir=config['log_dir'])

    # Initialize scheduler dynamically based on config
    scheduler = None
    if config['scheduler'] != None:
        scheduler = set_scheduler(optimizer, config)

    best_loss = float('inf')
    best_model_path = os.path.join(config['log_dir'], 'best_model.pth')
    checkpoint_path = os.path.join(config['log_dir'], 'checkpoint.pth')

    # Resume training if a checkpoint exists
    start_epoch = 0
    if os.path.exists(checkpoint_path):
        print(f"Resuming training from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model'])
        projector.load_state_dict(checkpoint['projector'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint['best_loss']
        if scheduler and 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])

    for epoch in range(start_epoch, config['epochs']):
        model.train()
        projector.train()
        total_loss = 0
        current_lr = optimizer.param_groups[0]['lr']

        for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{config['epochs']}")):
            z_anchor, z_easy_positive, z_positive, z_negative, z_hard_negative = unpack_contrastive_batch(batch, model, projector, device)

            # Compute loss
            loss = NTXent_4p_loss(
                z_anchor, z_easy_positive, z_positive, z_negative, z_hard_negative, temperature=config.get('temperature', 0.5)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        avg_loss = total_loss / len(train_loader)
        writer.add_scalar('Loss/Train', avg_loss, epoch)

        # Evaluate on the validation dataset
        val_loss = validate(model, projector, val_loader, device, temperature=config.get('temperature', 0.5))
        writer.add_scalar('Loss/Validation', val_loss, epoch)
        print(f"Epoch {epoch}: Training Loss = {avg_loss:.4f} Validation Loss = {val_loss:.4f} LR: {current_lr:.10f}")

        # Step the scheduler
        if scheduler:
            if isinstance(scheduler, ReduceLROnPlateau):
                scheduler.step(val_loss)  # Use validation loss for ReduceLROnPlateau
            else:
                scheduler.step()

        # Save the best model
        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            print(f"Best model saved with validation loss {best_loss:.4f}")
        writer.add_scalar('Learning Rate', current_lr, epoch)
    writer.close()
    return best_loss

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train contrastive model")
    parser.add_argument('--config', type=str, required=True, help="Path to the configuration file")
    parser.add_argument('--output_dir', type=str, default="logs/contrastive_stratified", help="Directory to save csv of training runs")
    parser.add_argument('--n_splits', type=int, default=5, help="Number of stratified splits")
    parser.add_argument('--csv_dir', type=str, help="Directory containing stratified CSV splits")
    parser.add_argument('--n_shots', type=int, default=None, help="Number of shots for few-shot learning (if applicable)")
    
    args = parser.parse_args()
    
    validation_losses = [] 
    print(args.config)
    config = load_config(str(args.config))
    
    for i in range(args.n_splits):
        print(f"Starting fold {i+1}/{args.n_splits}")
        fold_config = _copy.deepcopy(config)
        fold_config['train_csv'] = os.path.join(args.csv_dir, f'train_fold_{i+1}.csv')
        fold_config['val_csv'] = os.path.join(args.csv_dir, f'val_fold_{i+1}.csv')
        fold_config['log_dir'] = os.path.join(args.output_dir, f'fold_{i+1}')
        os.makedirs(fold_config['log_dir'], exist_ok=True)
        if args.n_shots is not None:
            fold_config['n_shots'] = args.n_shots
        
        best_val_loss = train(fold_config)
        validation_losses.append(best_val_loss)
        print(f"Fold {i+1} completed with best validation loss: {best_val_loss:.4f}")
        stats_df = pd.DataFrame({'fold': list(range(1, len(validation_losses) + 1)), 'best_val_loss': validation_losses})
        stats_df.to_csv(os.path.join(args.output_dir, "validation_losses.csv"), index=False)
