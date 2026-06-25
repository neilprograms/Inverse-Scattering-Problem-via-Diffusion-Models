# metrics_eta_ensemble.py
import h5py
import numpy as np
import ot
import properscoring as ps

def load_data(h5_file):
    """Load ground truth and predicted samples from HDF5."""
    with h5py.File(h5_file, "r") as f:
        eta = f['eta'][:]          # shape: (num_samples, H, W, C)
        eta_pred = f['eta_pred'][:]  # shape: (num_samples, num_ensembles, H, W, C)
    return eta, eta_pred

def compute_rrmse(eta, eta_pred):
    """Compute Relative Root Mean Square Error using ensemble mean."""
    # Take mean across ensembles
    eta_pred_mean = np.mean(eta_pred, axis=1)  # shape: (num_samples, H, W, C)
    rrmses = np.sqrt(np.sum((eta - eta_pred_mean)**2, axis=(1,2,3))) \
             / np.sqrt(np.sum(eta**2, axis=(1,2,3)))
    return np.mean(rrmses)

def compute_sinkhorn_divergence(eta, eta_pred, epsilon=0.01):
    """Compute Sinkhorn Divergence treating all ensemble predictions as a distribution."""
    num_samples, H, W, C = eta.shape
    _, num_ensembles, _, _, _ = eta_pred.shape

    # Flatten ground truth and ensemble predictions
    eta_flat = eta.reshape(num_samples, -1)
    eta_pred_flat = eta_pred.reshape(num_samples*num_ensembles, -1)

    # Uniform weights
    a = np.ones(len(eta_flat)) / len(eta_flat)
    b = np.ones(len(eta_pred_flat)) / len(eta_pred_flat)

    # Cost matrix (L2 distance squared)
    M = ot.dist(eta_flat, eta_pred_flat, metric='euclidean')**2

    # Sinkhorn divergence
    sd = ot.sinkhorn2(a, b, M, reg=epsilon)
    return sd

def compute_melr(eta, eta_pred):
    """Compute Mean Energy Log Ratio using ensemble mean."""
    eta_pred_mean = np.mean(eta_pred, axis=1)

    def energy_log_ratio(sample, pred):
        E_true = np.abs(np.fft.fftn(sample))**2
        E_pred = np.abs(np.fft.fftn(pred))**2
        return np.mean(np.log(E_pred / (E_true + 1e-12)))

    melrs = [energy_log_ratio(eta[i], eta_pred_mean[i]) for i in range(len(eta))]
    return np.mean(melrs)

def compute_crps(eta, eta_pred):
    """Compute CRPS with ensembles. Moves ensemble axis to last dimension."""
    crps_values = []
    for i in range(len(eta)):
        # Move ensemble axis (-2 -> last)
        forecast = np.moveaxis(eta_pred[i], 0, -1)  # now shape: (80,80,1,10)
        crps_val = ps.crps_ensemble(eta[i], forecast)
        crps_values.append(crps_val)
    return np.mean(crps_values)

if __name__ == "__main__":
    h5_file = "results_b_equinet_cnn_squares.h5"  # Replace with your file path
    eta, eta_pred = load_data(h5_file)

    rrmse = compute_rrmse(eta, eta_pred)
    sd = compute_sinkhorn_divergence(eta, eta_pred)
    melr = compute_melr(eta, eta_pred)
    crps = compute_crps(eta, eta_pred)

    print(f"RRMSE: {rrmse:.6f}")
    print(f"Sinkhorn Divergence: {sd:.6f}")
    print(f"MELR: {melr:.6f}")
    print(f"CRPS: {crps:.6f}")
