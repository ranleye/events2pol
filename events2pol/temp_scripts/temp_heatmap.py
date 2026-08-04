import sys
import os

# events2pol dir
target_dir = os.path.dirname(os.getcwd())
sys.path.insert(0, target_dir)

import argparse
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.optimize import minimize
from skimage.transform import resize as sk_resize

from events2pol.register import read_v2e_hdf5, compute_event_heatmap

# EVK4 full resolution
HW = (480, 640)

def main(args):
    heatmaps = []
    names = []
    input_path_obj = Path(args.input_dir)
    for entry in sorted(input_path_obj.glob('*.hdf5')):
        if entry.name.startswith('._'):
            continue
        print(entry)
        _, x, y, _ = read_v2e_hdf5(str(entry))
        print(len(x))
        heatmap = compute_event_heatmap(x, y, target_hw=HW)
        heatmap_denoised = median_filter(heatmap, size=5)
        heatmaps.append(heatmap_denoised)
        names.append(entry.stem)

    fig, axes = plt.subplots(1, len(heatmaps), figsize=(5 * len(heatmaps), 7), squeeze=False)
    for ax, heatmap, name in zip(axes[0], heatmaps, names):
        im = ax.imshow(heatmap, cmap='viridis', vmin=0, vmax=1)
        fig.colorbar(im, ax=ax, label='Event count (log1p, normalized)')
        ax.set_title(name)
        ax.axis('off')

    fig.savefig(args.output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description = 'N/A')
    parser.add_argument('--input_dir', required=True)
    parser.add_argument('--output_path', required=True)
    args = parser.parse_args()
    main(args)