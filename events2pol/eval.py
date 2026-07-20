"""
Evaluates checkpoint against test set

(1) Reports evaluation metrics:
    - DoLP: RMSE, SSIM, PSNR
    - AoP: MAE

(2) Visualizes predicted values vs. ground truth
    - Sigmoid mask applied to AoP
    - Difference images for both DoLP and AoP  

Notes:
  - AoP is recovered via 0.5 * atan2(sin, cos) for both GT and prediction,
    landing in [-π/2, π/2]; angular error is then mod-π symmetric.

Usage:
    python eval_polarization_new.py \
        --checkpoint_path checkpoints/e2p_unet_epochXXX.pth \
        --data_dir data/ \
        --gt_dir gt_labels/ \
        --output_dir eval_output/
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from skimage.metrics import structural_similarity as ssim
from tqdm import tqdm

EVENTS2POL_DIR = os.path.join(os.path.dirname(__file__), 'events-to-pol-u-net')
sys.path.insert(0, EVENTS2POL_DIR)
from train_polarization_new import PolarizationEventDataset  # noqa: E402

# Configure these if necessary
from model.model import UNet_v1 as model_arch  # noqa: E402
CHECKPOINT_NAME = 'UNet_v1_epoch_55'

def load_model(args, device):
    model = model_arch(num_bins=args.num_bins)
    checkpoint = torch.load(args.checkpoint_path, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['state_dict'])
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']} "
          f"(avg loss: {checkpoint['avg_loss']:.4f})")
    return model.to(device).eval()

def shift_aop_range(aop):
    return np.where(aop < 0, aop + np.pi, aop)

def rmse(img1, img2):
    return np.sqrt(np.mean((img1 - img2)**2))

def psnr(img1, img2, max_val=1.0):
    rmse_val = rmse(img1, img2)
    return 20 * np.log10(max_val / rmse_val)

def mae(img1, img2, mask=None):
    delta = np.abs(img1 - img2)
    min_angle_diff = np.minimum(delta, np.pi - delta)

    if mask is not None:
        return (min_angle_diff * mask).sum() / (mask.sum() + 1e-8)       # small constant added for numerical stability
    else:
        return np.mean(min_angle_diff)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

# TODO: Fix so that global args are taken as an argument
def evaluate_scene(model, scene, scene_name, device, out_path):
    voxel = scene['voxel'].unsqueeze(0).to(device)

    with torch.no_grad():
        pred = model(voxel)

    pred = pred[0]      # (1, 3, H, W) --> (3, H, W)
    pred_dolp = pred[0].clamp(0,1).cpu().numpy().astype(np.float32)
    pred_aop = 0.5 * torch.atan2(pred[1], pred[2]).cpu().numpy().astype(np.float32)

    gt = scene['gt']
    gt_dolp = gt[0].numpy()
    gt_aop  = 0.5 * torch.atan2(gt[1], gt[2]).numpy() 

    # DoLP metrics
    psnr_dolp = psnr(pred_dolp, gt_dolp)
    rmse_dolp = rmse(pred_dolp, gt_dolp) 
    ssim_dolp = ssim(pred_dolp, gt_dolp, data_range=1.0)

    # AoP metrics
    # 2 variants: Raw GT vs. Raw Pred., and Masked GT vs. Masked Pred.

    # Although we masked the pred. AoP with GT DoLP during training, we mask it with the pred. DoLP
    # here to reflect real-life usage of the network. The same is done for the visualized pred. AoP
    # below.

    gt_mask = sigmoid(200 * gt_dolp - 5)        
    pred_mask = sigmoid(200 * pred_dolp - 5)
    mae_aop_raw = mae(pred_aop, gt_aop)
    mae_aop_masked = mae(pred_aop, gt_aop, gt_mask)

    # -- Visualization --
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # -- DoLP --
    im1 = axes[0,0].imshow(gt_dolp, cmap='inferno', vmin=0, vmax=1)
    axes[0,0].set_title('GT DoLP')
    axes[0,0].axis('off')
    plt.colorbar(im1, ax=axes[0,0], fraction=0.046, pad=0.04)

    im2 = axes[0,1].imshow(pred_dolp, cmap='inferno', vmin=0, vmax=1)
    axes[0,1].set_title('Predicted DoLP')
    axes[0,1].axis('off')
    plt.colorbar(im2, ax=axes[0,1], fraction=0.046, pad=0.04)

    # DoLP - difference image
    dolp_diff = pred_dolp - gt_dolp

    im3 = axes[0,2].imshow(dolp_diff, cmap='coolwarm', vmin=-1, vmax=1)
    axes[0,2].set_title('Difference (DoLP)')
    axes[0,2].axis('off')
    plt.colorbar(im3, ax=axes[0,2], fraction=0.046, pad=0.04)

    pred_aop_shifted = shift_aop_range(pred_aop)
    gt_aop_shifted = shift_aop_range(gt_aop)

    # -- AoP --
    if args.mask == True:
        im4 = axes[1,0].imshow(gt_aop_shifted, cmap='hsv', alpha=gt_mask, vmin=0, vmax=np.pi)
        im5 = axes[1,1].imshow(pred_aop_shifted, cmap='hsv', alpha=pred_mask, vmin=0, vmax=np.pi)
    else:
        im4 = axes[1,0].imshow(gt_aop_shifted, cmap='hsv', vmin=0, vmax=np.pi)
        im5 = axes[1,1].imshow(pred_aop_shifted, cmap='hsv', vmin=0, vmax=np.pi)

    axes[1,0].set_title('GT AoP (rad)')
    axes[1,0].axis('off')
    plt.colorbar(im4, ax=axes[1,0], fraction=0.046, pad=0.04)

    axes[1,1].set_title('Predicted AoP (rad)')
    axes[1,1].axis('off')
    plt.colorbar(im5, ax=axes[1,1], fraction=0.046, pad=0.04)

    # AoP - difference image
    aop_diff = pred_aop - gt_aop
    # Wrapped difference image, range is [-pi / 2, pi / 2]

    # if aop_diff > 0:
    #     if np.abs(aop_diff) > np.pi / 2:
    #         true_aop_diff = -(np.pi - np.abs(aop_diff))
    #     else:
    #         true_aop_diff = aop_diff
    # else:
    #     if np.abs(aop_diff) > np.pi / 2:
    #         true_aop_diff = (np.pi - np.abs(aop_diff))
    #     else:
    #         true_aop_diff = aop_diff

    # TODO: Uncomment this later and make sure it's equivalent to above
    aop_diff = (aop_diff + np.pi / 2) % np.pi - (np.pi / 2)

    if args.mask == True:
        im6 = axes[1,2].imshow(aop_diff, cmap="coolwarm", alpha=gt_mask, vmin=-np.pi/2, vmax=np.pi/2)
    else:
        im6 = axes[1,2].imshow(aop_diff, cmap="coolwarm", vmin=-np.pi/2, vmax=np.pi/2)    
    
    axes[1,2].set_title('Difference (AoP)')
    axes[1,2].axis('off')
    plt.colorbar(im6, ax=axes[1,2], fraction=0.046, pad=0.04)

    # TODO: Fix so that file is saved under scene name
    plt.tight_layout()
    plt.savefig(os.path.join(out_path, f'{CHECKPOINT_NAME}_{scene_name}.png'), dpi=100)
    plt.close(fig)
    print(f"Saved: {os.path.join(out_path, f'{CHECKPOINT_NAME}_{scene_name}.png')}")

    return {
        'rmse_dolp':    rmse_dolp,
        'ssim_dolp':    ssim_dolp,
        'psnr_dolp':    psnr_dolp,
        'mae_aop_raw':  mae_aop_raw,
        'mae_aop_masked':   mae_aop_masked
    }

def main(args):
    if args.device == 'cpu':
        device = torch.device('cpu')
    else:
        device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')

    model = load_model(args, device)
    sensor_size = (480, 640)

    test_dataset = PolarizationEventDataset(
        args.data_dir, args.gt_dir, 'test',
        args.num_bins, sensor_size=sensor_size
    )
    print(f'Test scenes: {len(test_dataset)}')

    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    os.makedirs(os.path.join(args.output_dir, 'eval_images'), exist_ok=True)

    for idx in tqdm(range(len(test_dataset)), desc='Evaluating', unit='scene'):
        events_path = test_dataset.scenes[idx][0]
        scene_name  = os.path.basename(os.path.dirname(events_path))

        scene = test_dataset[idx]
        out_path = os.path.join(args.output_dir, 'eval_images')
        eval_metrics = evaluate_scene(model, scene, scene_name, device, out_path)
        eval_metrics['scene'] = scene_name
        results.append(eval_metrics)        

    csv_path = os.path.join(args.output_dir, 'eval_results.csv')
    metric_keys = ['rmse_dolp', 'ssim_dolp', 'psnr_dolp', 'mae_aop_raw', 'mae_aop_masked']
    fieldnames = ['scene'] + metric_keys
    
    with open(csv_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a checkpoint on the test set')
    parser.add_argument('--checkpoint_path', required=True,
                        help='Path to UNet checkpoint (.pth)')
    parser.add_argument('--data_dir', default='data/',
                        help='Root data dir (must contain test/ subdir)')
    parser.add_argument('--gt_dir', default='gt_labels/',
                        help='Root GT dir (must contain test/ subdir)')
    parser.add_argument('--output_dir', default='eval_output/',
                        help='Directory to write eval_results_unet.csv')
    parser.add_argument('--num_bins', type=int, default=600,
                        help='Temporal bins per voxel — must match training')
    parser.add_argument('--mask', default=True,
                        help='Apply sigmoid mask to visualized AoP')
    parser.add_argument('--device', default='0',
                        help='GPU index (e.g. 0), or "cpu"')
    args = parser.parse_args()
    main(args)
