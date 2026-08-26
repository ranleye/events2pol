import h5py
import numpy as np

# subfolder = Path("FLIR_images")
# filename = "calib_8_18_capture_2_ang_50.85.png"

# subfolder.mkdir(parents=True, exist_ok=True)
# file_path = subfolder / filename

def load_linear_stokes(h5_path, frame_index=0):
    with h5py.File(h5_path, 'r') as f:
        frame = f['camera/frames'][frame_index]
    raw = frame.squeeze().astype(np.float32)
    i0   = raw[0::2, 0::2]
    i45  = raw[0::2, 1::2]
    i135 = raw[1::2, 0::2]
    i90  = raw[1::2, 1::2]
    s0 = i0 + i90
    s1 = i0 - i90
    s2 = i45 - i135

    stokes_arr = np.stack((s0, s1, s2), axis=0) 
    return stokes_arr

def dolp_from_stokes(stokes_arr):
    """
    Computes DoLP array given linear Stokes arrays.
    """
    s0 = stokes_arr[0]
    s1 = stokes_arr[1]
    s2 = stokes_arr[2]
    dolp = np.sqrt(s1**2 + s2**2) / np.maximum(s0, 1e-6)
    return np.clip(dolp, 0.0, 1.0) 

def aop_from_stokes(stokes_arr):
    """
    Computes AoP array (in deg) given linear Stokes arrays.
    """
    s1 = stokes_arr[1]
    s2 = stokes_arr[2]
    aop_rad = 0.5 * np.arctan2(s2, s1)
    aop_rad = np.where(aop_rad < 0, aop_rad + np.pi, aop_rad)  # [0, π]
    return np.degrees(aop_rad) 
