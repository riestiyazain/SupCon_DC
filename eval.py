import os
import argparse
import torch
from torch.utils.data import DataLoader


from dataset.DistortedFolderEvalDataset import DistortedCSVEvalDataset
from tqdm import tqdm
from models.model_factory import get_model
from models.LinearClassifier import LinearClassifier
from utils import create_colormap, visualize_embeddings


def evaluate(model_name, model_path, output_path, img_size=224, batch_size=64, dataset_name="DistortedFolderEvalDataset", data_dir=None, eval_csv=None, classifier_path=None):
    """
    Evaluate the model and visualize embeddings using t-SNE.

    Args:
        model_name: Name of the model (e.g., "ViTWithFFT", "ResNetWithFFT").
        model_path: Path to the trained model file.
        data_dir: Path to the evaluation dataset directory.
        output_path: Path to save the t-SNE plot.
        img_size: Image size for evaluation.
        batch_size: Batch size for evaluation.
        dataset_name: Name of the dataset class to use.
        eval_csv: Path to the evaluation CSV file.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load the evaluation dataset
    dataset = DistortedCSVEvalDataset(csv_file=eval_csv, root_dir=data_dir, img_size=img_size)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=10, pin_memory=True)

    # Dynamically load the model
    config = {"model": {"type": model_name, "params": {"img_size": img_size}}}
    model = get_model(config)
    model = model.to(device)

    # Load the saved model state
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])  # Extract the "model" key
    else:
        model.load_state_dict(checkpoint)  # Directly load if it's a plain state_dict
    model.eval()
    
    if classifier_path:
        classifier = LinearClassifier(model.get_embed_dim(), len(dataset.label_names_list)).to(device)
        ckpt = torch.load(classifier_path, map_location=device)
        if "classifier_state_dict" in ckpt:
            classifier.load_state_dict(ckpt["classifier_state_dict"])
        else:
            classifier.load_state_dict(ckpt)
        classifier.eval()
        model = torch.nn.Sequential(model, classifier)

    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for imgs, labels in tqdm(dataloader, desc="Evaluating"):
            imgs = imgs.to(device)
            feats = model(imgs)  # Dynamically handle the forward pass
            if classifier_path:
                feats = feats[:, :classifier.linear1.out_features]
            all_embeddings.append(feats.cpu())
            all_labels.extend(labels)

    all_embeddings = torch.cat(all_embeddings).numpy()
    
    # uncomment to use specific colormap for same distortion classes
    # colormap = create_colormap(5)
    # visualize_embeddings(all_embeddings, all_labels, dataset.label_names_list, save_path=output_path, colormap=colormap)
    
    visualize_embeddings(all_embeddings, all_labels, dataset.label_names_list, save_path=os.path.join(output_path, "tsne.svg"), method='tsne', custom_labels=args.custom_labels)
    visualize_embeddings(all_embeddings, all_labels, dataset.label_names_list, save_path=os.path.join(output_path, "umap.svg"), method='umap', custom_labels=args.custom_labels)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the model and visualize embeddings")
    parser.add_argument("--model_name", type=str, required=True, help="Name of the model (e.g., ViTWithFFT, ResNetWithFFT)")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the trained model file")
    parser.add_argument("--data_dir", type=str, required=False, help="Path to the evaluation dataset directory")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save the t-SNE plot")
    parser.add_argument("--img_size", type=int, default=224, help="Image size for evaluation (default: 224)")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for evaluation (default: 64)")
    parser.add_argument("--classifier_path", type=str, required=False, help="Path to the trained classifier head (linear_classifier.pth)")
    parser.add_argument("--eval_csv", type=str, required=True, help="Path to the evaluation CSV file")
    parser.add_argument("--custom_labels", nargs='+', type=str, required=False, help="List of custom class labels")

    args = parser.parse_args()

    evaluate(
        model_name=args.model_name,
        model_path=args.model_path,
        data_dir=args.data_dir,
        output_path=args.output_path,
        img_size=args.img_size,
        batch_size=args.batch_size,
        eval_csv=args.eval_csv,
        classifier_path=args.classifier_path
    )