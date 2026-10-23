import h5py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from pathlib import Path

subfolder = Path("FLIR_images")
filename = "calib_10_21_126_9.png"

subfolder.mkdir(parents=True, exist_ok=True)
file_path = subfolder / filename

h5_path = 'data/gt_raw/FLIR Mono Polarization/calib_10_21_126_9.h5'  #set this to your capture
roi_side = 40  # square ROI side length, in pixels (sensor-image resolution is (H,W) = (1024, 1224))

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

# Let the user click the ROI's top-left origin directly on the sensor image.
pick_fig, pick_ax = plt.subplots()
pick_ax.imshow(aop_deg, cmap="hsv", vmin=0, vmax=180)
pick_ax.set_title(
    f"Click the top-left origin of the {roi_side}x{roi_side} ROI\n"
    "(left-click to reselect, right-click to undo, press Enter to confirm)"
)
pick_ax.axis("off")

preview_rect = Rectangle((0, 0), roi_side, roi_side, edgecolor="white", facecolor="none", linewidth=1.5)
preview_rect.set_visible(False)
pick_ax.add_patch(preview_rect)

def _update_preview_rect(event):
    if event.inaxes is not pick_ax or event.xdata is None:
        return
    if event.button == 1:  # left-click: place rectangle at new origin
        preview_rect.set_xy((event.xdata, event.ydata))
        preview_rect.set_visible(True)
    elif event.button == 3:  # right-click: undo
        preview_rect.set_visible(False)
    pick_fig.canvas.draw_idle()

pick_fig.canvas.mpl_connect("button_press_event", _update_preview_rect)

origins = plt.ginput(n=-1, timeout=0)
plt.close(pick_fig)
origin = origins[-1]

origin_x = int(round(origin[0]))
origin_y = int(round(origin[1]))
roi_x = (origin_x, origin_x + roi_side)
roi_y = (origin_y, origin_y + roi_side)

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
