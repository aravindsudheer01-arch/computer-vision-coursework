"""Train once, select on validation, then score the reserved test set."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from autoencoder import (DenoisingAutoencoder, NoisyFaces, seed_everything,
                         load_faces, make_splits, fit, predict, score,
                         gaussian_baseline, psnr_per_image, load_checkpoint)

CONFIG = {'seed': 42, 'split_seed': 42, 'loader_seed': 43,
          'validation_noise_seed': 44, 'test_noise_seed': 45,
          'sigma': .15, 'epochs': 30, 'batch_size': 64,
          'latent_dim': 128, 'learning_rate': .001, 'weight_decay': .0001,
          'training_loss_reduction': 'sum', 'device': 'cpu'}


def make_figures(output, history, best_epoch, clean, noisy, blurred, reconstructed, metrics):
    figures = output / 'figures'
    figures.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
    ax.plot([h['epoch'] for h in history], [h['train_online_mse'] for h in history],
            label='Training (online)', color='#718096')
    ax.plot([h['epoch'] for h in history], [h['validation_mse'] for h in history],
            label='Validation (fixed noise)', color='#176b64')
    ax.axvline(best_epoch, color='#bc6c25', linestyle='--', label=f'Selected epoch {best_epoch}')
    ax.set(xlabel='Epoch', ylabel='Mean squared error per pixel',
           title='Checkpoint selection uses validation only')
    ax.legend(); ax.grid(alpha=.15)
    fig.savefig(figures / 'learning_curve.png', dpi=160); plt.close(fig)

    # First six in the seeded test order: chosen before seeing model outputs.
    fig, axes = plt.subplots(6, 4, figsize=(9, 12), constrained_layout=True)
    for col, (label, data) in enumerate([('Clean target', clean), ('Noisy input', noisy),
                                        ('Gaussian baseline', blurred), ('Autoencoder', reconstructed)]):
        psnr = psnr_per_image(data, clean)
        for row in range(6):
            axes[row, col].imshow(data[row, 0], cmap='gray', vmin=0, vmax=1)
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
            axes[row, col].set_title(label if row == 0 else '', fontsize=11)
            axes[row, col].set_xlabel(f'Test example {row+1}' if col == 0 else f'{psnr[row]:.2f} dB', fontsize=9)
    fig.suptitle('Denoising grayscale faces | Monash ECE4179 coursework\n'
                 'First six test examples · identical noisy inputs · fixed intensity scale', fontsize=13)
    fig.savefig(figures / 'denoising_comparison.png', dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    names=['noisy', 'gaussian', 'autoencoder']
    vals=[metrics[n]['mean_psnr_db'] for n in names]
    bars=ax.bar(['Noisy input', 'Gaussian baseline', 'Autoencoder'], vals,
                color=['#a0aec0','#829c92','#176b64'], width=.6)
    ax.bar_label(bars, fmt='%.2f dB', padding=6)
    ax.set(ylim=(0,max(vals)*1.2),ylabel='Mean per-image PSNR (dB)',
           title=f'Fixed-noise evaluation on {len(clean)} reserved test images')
    fig.savefig(figures / 'test_psnr.png', dpi=160); plt.close(fig)


def run(data_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = dict(CONFIG)
    seed_everything(config['seed'])
    data_hash = hashlib.sha256(Path(data_path).read_bytes()).hexdigest()
    images = load_faces(data_path)
    splits = make_splits(images, config['split_seed'])
    train_data = NoisyFaces(images[splits['train']], config['sigma'])
    validation_data = NoisyFaces(images[splits['validation']], config['sigma'],
                                 config['validation_noise_seed'])
    train_loader = DataLoader(train_data, batch_size=config['batch_size'], shuffle=True,
                              generator=torch.Generator().manual_seed(config['loader_seed']))
    validation_loader = DataLoader(validation_data, batch_size=config['batch_size'])
    model = DenoisingAutoencoder(config['latent_dim'])
    history, best_epoch = fit(model, train_loader, validation_loader, config['epochs'],
                              config['learning_rate'], config['weight_decay'])
    checkpoint = {'format_version': 1, 'state_dict': model.state_dict(), 'config': config,
                  'selected_epoch': best_epoch, 'dataset_sha256': data_hash,
                  'split_indices': splits,
                  'preprocessing': 'uint8 grayscale -> PIL bilinear 32x32 -> float [0,1]',
                  'coursework': 'Monash University ECE4179, 2025, Assignment Task 2'}
    torch.save(checkpoint, output / 'best_autoencoder.pt')
    reloaded, _ = load_checkpoint(output / 'best_autoencoder.pt')

    # Test data never enters fit() or checkpoint selection.
    test_data = NoisyFaces(images[splits['test']], config['sigma'], config['test_noise_seed'])
    test_loader = DataLoader(test_data, batch_size=config['batch_size'])
    noisy, clean, reconstructed = predict(reloaded, test_loader)
    with torch.no_grad():
        torch.testing.assert_close(model(noisy[:8]), reloaded(noisy[:8]), rtol=0, atol=0)
    blurred = gaussian_baseline(noisy)
    metrics = {name: score(pred, clean) for name, pred in
               [('noisy',noisy), ('gaussian',blurred), ('autoencoder',reconstructed)]}
    report = {'config': config, 'dataset_sha256': data_hash,
              'split_sizes': {k:len(v) for k,v in splits.items()},
              'selected_epoch': best_epoch,
              'best_validation_mse': min(h['validation_mse'] for h in history),
              'metrics': metrics,
              'ae_psnr_gain_over_noisy_db': metrics['autoencoder']['mean_psnr_db']-metrics['noisy']['mean_psnr_db'],
              'ae_psnr_gain_over_gaussian_db': metrics['autoencoder']['mean_psnr_db']-metrics['gaussian']['mean_psnr_db'],
              'checkpoint_reload_verified': True,
              'python': platform.python_version(),
              'packages': {p:importlib.metadata.version(p) for p in ['torch','torchvision','numpy','Pillow','matplotlib']},
              'limitations': ['Single training seed and synthetic noise level',
                              'Image-level split; subject identities not supplied or verified',
                              'No claim of superiority to modern denoisers',
                              'Earlier coursework used this dataset; this is a new reserved split, not a new external benchmark']}
    (output/'metrics.json').write_text(json.dumps(report, indent=2)+'\n')
    (output/'splits.json').write_text(json.dumps(splits, indent=2)+'\n')
    (output/'history.json').write_text(json.dumps(history, indent=2)+'\n')
    with (output/'per_image_metrics.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['source_index','noisy_psnr_db','gaussian_psnr_db','autoencoder_psnr_db'])
        writer.writerows(zip(splits['test'],*(psnr_per_image(p,clean).tolist() for p in [noisy,blurred,reconstructed])))
    np.savez_compressed(output/'predictions.npz', noisy=noisy.numpy(),clean=clean.numpy(),
                        gaussian=blurred.numpy(),reconstructed=reconstructed.numpy())
    make_figures(output, history, best_epoch, clean, noisy, blurred, reconstructed, metrics)
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/face_data.npy')
    parser.add_argument('--output', default='results')
    args=parser.parse_args()
    run(args.data,args.output)
