import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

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
    return np.sqrt(s1**2 + s2**2) / s0

def aop_from_stokes(stokes_arr):
    """
    Computes AoP array (in deg) given linear Stokes arrays.
    """
    s1 = stokes_arr[1]
    s2 = stokes_arr[2]
    aop_rad = 0.5 * np.arctan2(s2, s1)
    aop_rad = np.where(aop_rad < 0, aop_rad + np.pi, aop_rad)  # [0, π]
    return np.degrees(aop_rad) 

h5_path = 'data/gt_raw/FLIR Mono Polarization/calib_8_18_capture_2.h5'  #set this to your capture
# Choose ROI (resolution shape is (H,W) = (1024, 1224))
roi_x = (550, 640)
roi_y = (330, 420)

# Read frame from h5 file (assuming h5 consists of single frame)
with h5py.File(h5_path, "r") as f:
    frame = f["camera/frames"][0]

raw = frame.squeeze().astype(np.float32)   # your Mono16 raw frame
i0   = raw[0::2, 0::2]
i45  = raw[0::2, 1::2]
i135 = raw[1::2, 0::2]
i90  = raw[1::2, 1::2]
s1 = i0 - i90
s2 = i45 - i135
aop_rad = 0.5 * np.arctan2(s2, s1)
aop_rad = np.where(aop_rad < 0, aop_rad + np.pi, aop_rad)  # [0, π]
aop_deg = np.degrees(aop_rad)

roi_aop = aop_deg[roi_y[0]:roi_y[1], roi_x[0]:roi_x[1]]
roi_theta = np.radians(roi_aop) * 2  # double angle: AoP is 180°-periodic
roi_mean_deg = np.degrees(np.arctan2(np.sin(roi_theta).mean(), np.cos(roi_theta).mean()) / 2) % 180
print(f"Mean AoP in ROI: {roi_mean_deg:.2f} deg")

# Save aop_deg as npy file at file_path, and visualize
np.save(file_path.with_suffix(".npy"), aop_deg)

fig, ax = plt.subplots()
im = ax.imshow(aop_deg, cmap="hsv", vmin=0, vmax=180)
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("AoP (degrees)")
ax.set_title("Angle of Linear Polarization")
roi_rect = Rectangle(
    (roi_x[0], roi_y[0]),
    roi_x[1] - roi_x[0],
    roi_y[1] - roi_y[0],
    edgecolor="white",
    facecolor="none",
    linewidth=1.5,
)
ax.add_patch(roi_rect)
ax.axis("off")
fig.savefig(file_path, dpi=150, bbox_inches="tight")
plt.close(fig)
