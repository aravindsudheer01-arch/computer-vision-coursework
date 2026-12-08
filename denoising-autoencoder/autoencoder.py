"""Monash ECE4179 coursework: Aravind Sudheer's portfolio edition.

The coursework specified a shallow fully connected denoising autoencoder.
See CONTRIBUTIONS.md for original work, template credit and later revisions.
"""
from copy import deepcopy
import hashlib
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def seed_everything(seed=42):
    """This small experiment runs on CPU for repeatability and accessibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)


def load_faces(path):
    """Read only; preserve the supplied PIL resize / ToTensor preprocessing."""
    raw = np.load(path, allow_pickle=False)
    if raw.dtype != np.uint8 or raw.ndim != 3 or raw.shape[1:] != (64, 64):
        raise ValueError('Expected uint8 grayscale faces with shape (N, 64, 64).')
    transform = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((32, 32)), transforms.ToTensor()
    ])
    return torch.stack([transform(image) for image in raw])


def make_splits(images, seed=42):
    """Seeded 70/15/15 image split; refuse exact duplicates before splitting."""
    n = len(images)
    if n < 20:
        raise ValueError('At least 20 images are required for this experiment.')
    hashes = [hashlib.sha256(x.numpy().tobytes()).hexdigest() for x in images]
    if len(set(hashes)) != n:
        raise ValueError('Duplicate images found: group/deduplicate before splitting.')
    indices = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    train_end, val_end = int(n * .7), int(n * .7) + int(n * .15)
    return {"train": indices[:train_end].tolist(),
            "validation": indices[train_end:val_end].tolist(),
            "test": indices[val_end:].tolist()}


def corrupt(clean, sigma=.15, generator=None):
    noise = torch.randn(clean.shape, generator=generator, dtype=clean.dtype)
    return (clean + sigma * noise).clamp(0, 1)


class NoisyFaces(Dataset):
    """Fresh noise for training; a dedicated fixed noise draw for evaluation."""
    def __init__(self, clean, sigma=.15, fixed_seed=None):
        self.clean = clean
        self.sigma = sigma
        self.noisy = None
        if fixed_seed is not None:
            self.noisy = corrupt(clean, sigma,
                                 torch.Generator().manual_seed(fixed_seed))

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, i):
        noisy = corrupt(self.clean[i], self.sigma) if self.noisy is None else self.noisy[i]
        return noisy, self.clean[i]


class DenoisingAutoencoder(nn.Module):
    """Original submission architecture, with explicit parameters."""
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(nn.Flatten(), nn.Linear(1024, latent_dim),
                                     nn.BatchNorm1d(latent_dim), nn.LeakyReLU(.2))
        self.decoder = nn.Sequential(nn.Linear(latent_dim, 1024), nn.Sigmoid())

    def forward(self, x):
        return self.decoder(self.encoder(x)).view(-1, 1, 32, 32)


@torch.no_grad()
def evaluate_mse(model, loader):
    """Pixel-weighted MSE; a short final batch gets its correct weight."""
    model.eval()
    squared_error, pixels = 0., 0
    for noisy, clean in loader:
        squared_error += F.mse_loss(model(noisy), clean, reduction='sum').item()
        pixels += clean.numel()
    if pixels == 0:
        raise ValueError('Cannot evaluate an empty dataset.')
    return squared_error / pixels


def fit(model, train_loader, validation_loader, epochs=30, lr=.001, weight_decay=.0001):
    """No test loader is accepted: only validation can choose a checkpoint."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_state, best_loss, best_epoch = None, float('inf'), None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        squared_error, pixels = 0., 0
        for noisy, clean in train_loader:
            optimizer.zero_grad()
            # Retain the original submission's summed-MSE optimisation.
            # Metrics below are normalised per pixel, independent of batch size.
            loss = F.mse_loss(model(noisy), clean, reduction='sum')
            loss.backward()
            optimizer.step()
            squared_error += loss.item()
            pixels += clean.numel()
        validation_mse = evaluate_mse(model, validation_loader)
        history.append({'epoch': epoch, 'train_online_mse': squared_error / pixels,
                        'validation_mse': validation_mse})
        if validation_mse < best_loss:
            best_loss, best_epoch = validation_mse, epoch
            best_state = deepcopy(model.state_dict())
        if epoch == 1 or epoch % 5 == 0:
            print(f'Epoch {epoch:02d}: train {squared_error/pixels:.6f}, '
                  f'validation {validation_mse:.6f}')
    if best_state is None:
        raise ValueError('Training needs at least one finite validation result.')
    model.load_state_dict(best_state)
    model.eval()
    return history, best_epoch


def psnr_per_image(prediction, target):
    """Mean across pixels FIRST; then callers average the per-image dB values."""
    mse = (prediction - target).square().flatten(1).mean(1)
    # Pixel range is [0,1]; zero MSE correctly gives +infinity.
    return -10 * torch.log10(mse)


def gaussian_baseline(noisy):
    """Fixed 3x3 Gaussian-like blur; not tuned on validation or test data."""
    weights = noisy.new_tensor([1., 2., 1.])
    kernel = torch.outer(weights, weights).view(1, 1, 3, 3) / 16
    return F.conv2d(F.pad(noisy, (1, 1, 1, 1), mode='reflect'), kernel)


@torch.no_grad()
def predict(model, loader):
    model.eval()
    inputs, targets, outputs = [], [], []
    for noisy, clean in loader:
        inputs.append(noisy)
        targets.append(clean)
        outputs.append(model(noisy))
    return torch.cat(inputs), torch.cat(targets), torch.cat(outputs)


def score(prediction, clean):
    values = psnr_per_image(prediction, clean)
    return {'mse_per_pixel': float(F.mse_loss(prediction, clean)),
            'mean_psnr_db': float(values.mean()),
            'std_psnr_db': float(values.std(unbiased=False))}


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['format_version'] != 1:
        raise ValueError('Unsupported checkpoint format.')
    model = DenoisingAutoencoder(checkpoint['config']['latent_dim'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.eval(), checkpoint
