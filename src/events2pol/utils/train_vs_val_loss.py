import numpy as np
import matplotlib.pyplot as plt
import torch, glob, os

ckpt_dir = "checkpoints/"

file_count = len([f for f in os.listdir(ckpt_dir) if os.path.isfile(os.path.join(ckpt_dir, f))])

train_losses = np.zeros(file_count, dtype=float)
val_losses = np.zeros(file_count, dtype=float)

for index, path in enumerate(sorted(glob.glob(os.path.join(ckpt_dir, "pol_etnet_epoch*.pth")))):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    train_losses[index] = ckpt['avg_loss']
    val_losses[index] = ckpt['avg_val_loss']
    print(f"Epoch {ckpt['epoch']:3d}  train={ckpt['avg_loss']:.4f}  val={ckpt['avg_val_loss']:.4f}")

epochs = range(1, file_count + 1)

plt.plot(epochs, train_losses, label='Training loss')
plt.plot(epochs, val_losses, label='Validation loss')

plt.ylabel('Loss')
plt.xlabel('Epoch')

plt.legend()
plt.show()