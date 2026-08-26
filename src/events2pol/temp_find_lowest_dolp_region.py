import numpy as np
from events2pol.utils.FLIR_utils import load_linear_stokes, dolp_from_stokes

def main():
    window_size = 8

    h5_path = 'data/gt_raw/FLIR Mono Polarization/scene_b1.h5'
    stokes_arr = load_linear_stokes(h5_path)
    dolp_arr = dolp_from_stokes(stokes_arr)

    # Get image dimensions
    w = dolp_arr.shape[1]
    h = dolp_arr.shape[0]

    # Sweep 8x8 window over DoLP image and report region with lowest DoLP
    min_dolp = 1
    min_x = 0
    min_y = 0
    for i in range(0, w - window_size + 1):
        for j in range(0, h - window_size + 1):
            # Get window average
            window = dolp_arr[j:j+window_size, i:i+window_size]
            avg_dolp = np.sum(window) / (window_size**2)
            if avg_dolp < min_dolp:
                min_dolp = avg_dolp
                min_x = i
                min_y = j

    print(f"Minimum DoLP: {min_dolp}")
    print(f"Window coords. (x): ({min_x}, {min_x+window_size})")
    print(f"Window coords. (y): ({min_y}, {min_y+window_size})")

if __name__ == '__main__':
    main()