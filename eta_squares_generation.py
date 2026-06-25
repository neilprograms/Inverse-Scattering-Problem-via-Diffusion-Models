import numpy as np
import matplotlib.pyplot as plt
import h5py

# Parameters
N = 80  # Grid resolution
n = 500  # Number of perturbation samples
h = 1 / (N - 1)
c = np.ones((N, N))  # Background wavespeed

# Grid coordinates
xi = h * np.arange(N) - 0.5
yi = h * np.arange(N) - 0.5
Xi, Yi = np.meshgrid(xi, yi)

# Extended simulation domain with PML
npml = 20
x = np.concatenate([xi[0] + h * np.arange(-npml, 0),
                    xi,
                    xi[-1] + h * np.arange(1, npml + 1)])
y = np.concatenate([yi[0] + h * np.arange(-npml, 0),
                    yi,
                    yi[-1] + h * np.arange(1, npml + 1)])
X, Y = np.meshgrid(x, y)

# Scatterer generation parameters
ns_max = 20
ns = 20
scatter_width_per_mesh = 10
delta_m = 0.2

# Initialize storage
etas = np.zeros((N**2, n))

# Generate perturbations
for i in range(n):
    r_tmp = 0.35 * np.sqrt(np.random.rand(ns_max))
    theta_tmp = 2 * np.pi * np.random.rand(ns_max)
    centres = np.stack((r_tmp * np.cos(theta_tmp), r_tmp * np.sin(theta_tmp)), axis=1)
    
    eta = np.zeros(N**2)
    
    for ii in range(ns):
        Xi_tmp = Xi.flatten() - centres[ii, 0]
        Yi_tmp = Yi.flatten() - centres[ii, 1]
        
        eta_new = (np.abs(Xi_tmp) <= 0.5 * scatter_width_per_mesh * h) & \
                  (np.abs(Yi_tmp) <= 0.5 * scatter_width_per_mesh * h)
        
        eta += delta_m * eta_new.astype(float)
    
    etas[:, i] = eta

print("shape: ", etas.shape)

# Display an example perturbation
plt.figure(figsize=(5, 5))
plt.imshow(etas[:, 1].reshape(N, N), extent=[xi[0], xi[-1], yi[0], yi[-1]], origin='lower')
plt.colorbar(label='Perturbation Amplitude')
plt.title('Example Perturbation')
plt.show()

# Save to HDF5
with h5py.File('eta_squares.h5', 'w') as f:
    f.create_dataset('/eta', data=etas)

