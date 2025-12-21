import torch
import torch.nn.functional as F

def NTXent_4p_loss(z_anchor, z_easy_positive, z_positive, z_negatives, z_hard_negatives, temperature=0.5):
    """
    NT-Xent loss with hard negatives.

    Args:
        z_anchor: Tensor of shape (B, D) - Anchor embeddings.
        z_positive: Tensor of shape (B, D) - Positive embeddings.
        z_negatives: Tensor of shape (B, N, D) - Negative embeddings (N negatives per anchor).
        z_hard_negatives: Tensor of shape (B, M, D) - Hard negative embeddings (M hard negatives per anchor).
        temperature: Temperature scaling parameter.

    Returns:
        loss: NT-Xent loss value.
    """
    # Ensure z_negatives and z_hard_negatives are 3D tensors
    if z_negatives.dim() == 2:  # If z_negatives is (B, D), make it (B, 1, D)
        z_negatives = z_negatives.unsqueeze(1)
    if z_hard_negatives.dim() == 2:  # If z_hard_negatives is (B, D), make it (B, 1, D)
        z_hard_negatives = z_hard_negatives.unsqueeze(1)

    # Normalize embeddings
    z_anchor = F.normalize(z_anchor, p=2, dim=1)
    z_easy_positive = F.normalize(z_easy_positive, p=2, dim=1)
    z_positive = F.normalize(z_positive, p=2, dim=1)
    z_negatives = F.normalize(z_negatives, p=2, dim=2)  # Normalize along the embedding dimension
    z_hard_negatives = F.normalize(z_hard_negatives, p=2, dim=2)

    # Compute positive similarity
    easy_pos_sim = torch.exp(F.cosine_similarity(z_anchor, z_easy_positive) / temperature)  # Shape: (B,)
    pos_sim = torch.exp(F.cosine_similarity(z_anchor, z_positive) / temperature)  # Shape: (B,)

    # Compute negative similarities
    neg_sim = torch.exp(torch.bmm(z_anchor.unsqueeze(1), z_negatives.permute(0, 2, 1)) / temperature)  # Shape: (B, N)
    neg_sim = neg_sim.sum(dim=1)  # Sum over all negatives for each anchor

    # Compute hard negative similarities
    hard_neg_sim = torch.exp(torch.bmm(z_anchor.unsqueeze(1), z_hard_negatives.permute(0, 2, 1)) / temperature)  # Shape: (B, M)
    hard_neg_sim = hard_neg_sim.sum(dim=1)  # Sum over all hard negatives for each anchor

    # Compute denominator
    denominator = easy_pos_sim + pos_sim + neg_sim + hard_neg_sim  # Shape: (B,)

    # Compute NT-Xent loss
    loss = -torch.log((pos_sim + easy_pos_sim) / denominator).mean()

    return loss