import yaml
import os
import random
import numpy as np
import torch
from torch.optim.lr_scheduler import StepLR, ExponentialLR, ReduceLROnPlateau
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import umap

def load_config(config_path):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)
    
    
def set_seed(seed):
    """
    Set the random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
        
def set_scheduler(optimizer, config):
    scheduler_config = config['scheduler']
    scheduler_type = scheduler_config['type']
    scheduler_params = scheduler_config.get('params', {})

    if scheduler_type == 'StepLR':
        scheduler = StepLR(optimizer, **scheduler_params)
    elif scheduler_type == 'ExponentialLR':
        scheduler = ExponentialLR(optimizer, **scheduler_params)
    elif scheduler_type == 'ReduceLROnPlateau':
        scheduler = ReduceLROnPlateau(optimizer, **scheduler_params)
    else:
        raise ValueError(f"Unsupported scheduler type: {scheduler_type}")
    
    return scheduler


# Define a fixed colormap for the classes (adjust the colors and number of colors as per your need)
def create_colormap_lvq(num_classes):
    colors = plt.cm.tab10(np.linspace(0, 1, 9))  # Generates a colormap with distinct colors
    used_colors = [colors[1],colors[4],colors[6],colors[7],colors[8]]
    return used_colors # Mapping class index to colors

def create_colormap(num_classes):
    colors = plt.cm.nipy_spectral(np.linspace(0, 1, num_classes))  # Generates a colormap with distinct colors
    return colors



def visualize_embeddings(embeddings, labels, label_names, save_path='tsne_plot.png', method='tsne', custom_labels=None, colormap=None):
    """
    Visualize embeddings using t-SNE or UMAP.

    Args:
        embeddings: numpy array or tensor of shape (n_samples, n_features)
        labels: list or array of integer labels
        label_names: list of label names (strings)
        save_path: path to save the plot
        method: 'tsne' or 'umap'
    """
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.cpu().numpy()

    if method.lower() == 'tsne':
        tsne = TSNE(n_components=2, perplexity=55, random_state=42, n_iter=1000)
        reduced = tsne.fit_transform(embeddings)
        title = "t-SNE of Distortion Embeddings"
    elif method.lower() == 'umap':
        reducer = umap.UMAP(n_components=2, random_state=42)
        print("Fitting UMAP...")
        reduced = reducer.fit_transform(embeddings)
        title = "UMAP of Distortion Embeddings"
    else:
        raise ValueError("method must be 'tsne' or 'umap'")

    plt.figure(figsize=(10, 8))
    if colormap is not None:
        for i, name in enumerate(label_names):
            idx = [j for j, l in enumerate(labels) if l == i]
            plt.scatter(reduced[idx, 0], reduced[idx, 1], label=name, alpha=0.6, color=colormap[i])
    else:
        for i, name in enumerate(label_names):
            idx = [j for j, l in enumerate(labels) if l == i]
            plt.scatter(reduced[idx, 0], reduced[idx, 1], label=name, alpha=0.6)
    
    if custom_labels is not None:
        plt.legend(custom_labels, fontsize=16)
    else:
        plt.legend(fontsize=16)
    # plt.title(title, fontsize=20)
    plt.tick_params(axis='both', which='major', labelsize=18)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    
    
def unpack_contrastive_batch(batch, model, projector, device):
    (anchor_view, easy_positive_view), positive_view, negative_view, hard_negative_view = batch

    # Move inputs to the device
    anchor_view = anchor_view.to(device)  # Anchor view
    easy_positive_view = easy_positive_view.to(device)  # Easy positive view
    positive_view = positive_view.to(device)  # Positive view
    negative_view = negative_view.to(device)  # Negative view
    hard_negative_view = hard_negative_view.to(device)  # Hard negative view

    # Compute embeddings using the model
    h_anchor = model(anchor_view)
    h_easy_positive = model(easy_positive_view)
    h_positive = model(positive_view)
    h_negative = model(negative_view)
    h_hard_negative = model(hard_negative_view)

    # Project embeddings
    z_anchor = projector(h_anchor)
    z_easy_positive = projector(h_easy_positive)
    z_positive = projector(h_positive)
    z_negative = projector(h_negative)
    z_hard_negative = projector(h_hard_negative)

    # Normalize embeddings
    z_anchor = F.normalize(z_anchor, p=2, dim=1)
    z_easy_positive = F.normalize(z_easy_positive, p=2, dim=1)
    z_positive = F.normalize(z_positive, p=2, dim=1)
    z_negative = F.normalize(z_negative, p=2, dim=1)
    z_hard_negative = F.normalize(z_hard_negative, p=2, dim=1)
    
    return z_anchor, z_easy_positive, z_positive, z_negative, z_hard_negative