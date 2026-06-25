import numpy as np
from scipy.ndimage import gaussian_filter
import h5py
import matplotlib.pyplot as plt

filename = input("Filename: ")
num = int(input("Image number to display: "))
def load_eta_data(data_path: str, N: int, blur_sigma: float,
                  normalize: bool = False):
  """Loads and processes η data from an HDF5 file.

  Args:
    data_path: Path to the 'eta.h5' file.
    N: Number of samples to load.
    blur_sigma: Sigma value for the Gaussian blur.
    normalize: If True, normalizes the data and returns the normalization constants.

  Returns:
    If normalize is True:
      tuple: (eta, mean_eta, std_eta) where eta is the normalized data.
    Otherwise:
      np.ndarray: The processed (but not normalized) eta data.
  """
  with h5py.File(data_path, "r") as f:
    raw_eta = f["/eta"][:, :N]  # shape (6400, N)

    raw_eta = raw_eta.T  # shape (N, 6400)

    neta = int(np.sqrt(raw_eta.shape[1]))
    assert neta * neta == raw_eta.shape[1], "Each image must be square."

    eta = raw_eta.reshape(N, neta, neta)

  # Apply Gaussian blur with transpose (for consistency with MATLAB)
  eta = np.stack([gaussian_filter(img.T, sigma=blur_sigma) for img in eta]).astype("float32")

  if normalize:
    mean_eta = np.mean(eta, axis=0)
    std_eta = np.std(eta)
    eta = (eta - mean_eta) / std_eta
    return eta, mean_eta, std_eta
  else:
    return eta

eta = load_eta_data(filename, N=500, blur_sigma=0, normalize=False)
print("shape of eta file (num_images, W, H):", eta.shape)

# Display a sample
def show_eta_samples(eta_array, image_num, cmap="jet"):
    plt.figure(figsize=(5, 5))
    plt.imshow(eta_array[image_num], cmap=cmap, origin='lower')
    plt.title(f"Sample {image_num}")
    plt.colorbar(label='Perturbation Amplitude')
    plt.axis("off")
    plt.tight_layout()
    plt.show()

# Call the display function
show_eta_samples(eta, image_num=num, cmap="viridis") 