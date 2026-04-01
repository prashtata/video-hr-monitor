import torch
import torch.nn.functional as F


def gaussian_target(freqs, centers, sigma=0.1):
    """
    freqs: (F,)
    centers: (B, T)
    returns: (B, T, F)
    """
    freqs = freqs.view(1, 1, -1)  # (1,1,F)
    centers = centers.unsqueeze(-1)  # (B,T,1)

    target = torch.exp(-((freqs - centers) ** 2) / (2 * sigma ** 2))
    target = target / (target.sum(dim=-1, keepdim=True) + 1e-6)

    return target


def compute_loss(p, target, hr_pred, lambda_smooth=0.1):
    """
    p: (B, T, F)
    target: (B, T, F)
    hr_pred: (B, T)
    """

    # KL divergence (important)
    loss_freq = F.kl_div(
        p.log(),
        target,
        reduction="batchmean"
    )

    # Smoothness loss
    loss_smooth = torch.mean(torch.abs(hr_pred[:, 1:] - hr_pred[:, :-1]))

    return loss_freq + lambda_smooth * loss_smooth