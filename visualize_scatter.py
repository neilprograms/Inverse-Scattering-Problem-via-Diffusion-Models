
import h5py
import numpy as np
import matplotlib.pyplot as plt

filename = '/Users/neilkakhandiki/Downloads/10hsquares_testdata/scatter_order_4.h5'
Ntheta = 80  # or whatever you used

with h5py.File(filename, 'r') as f:
    for key in f.keys():
        print(f"{key}: shape={f[key].shape}")


with h5py.File(filename, 'r') as f:
    scatter_real = f['/scatter_real_freq_10'][:]  # shape: (Ntheta^2, n)
    scatter_imag = f['/scatter_imag_freq_10'][:]

# Choose one sample
sample_id = 489  # sample index (0-based)
scatter = scatter_real[:, sample_id] + 1j * scatter_imag[:, sample_id]

scatter_matrix = scatter_real[0].reshape(Ntheta, Ntheta)

# Plot
plt.figure(figsize=(6,6))
plt.imshow(np.abs(scatter_matrix), cmap='viridis', origin='lower')
plt.colorbar(label='Scattered Field')
plt.xlabel('Receiver Direction Index')
plt.ylabel('Source Direction Index')
plt.title('Scattering Field (Magnitude) for Sample {}'.format(sample_id))
plt.tight_layout()
plt.show()