"""Small controls with known answers, independent of evaluation labels."""
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import expm
from spectral import observe, power, forward, inverse, plain_gain, calibrated_gain, correct


def main():
    rng = np.random.default_rng(24)
    x = rng.uniform(.1, .9, size=(37,8,8)).astype(np.float32)
    for boundary, basis in [("reflect","dct"),("periodic","fft")]:
        # Matrix exponential of the 1-D graph Laplacian gives a separate implementation.
        d = np.eye(8) - np.roll(np.eye(8),1,axis=1)
        if boundary == "reflect":
            d = d[:-1]
        rho = .055
        kernel = expm(-.5*(rho*8)**2*(d.T@d))
        reference = kernel @ x @ kernel.T
        y = observe(x,rho,None,boundary)
        np.testing.assert_allclose(y,reference,atol=1e-7)
        np.testing.assert_allclose(y.mean(axis=(1,2)),x.mean(axis=(1,2)),atol=1e-7)
        p, t = power(x,basis), power(y,basis)
        np.testing.assert_allclose(correct(y,basis,plain_gain(p,t)),x,atol=3e-7)
        np.testing.assert_allclose(plain_gain(p,t),calibrated_gain(p,t,0),rtol=1e-12)
    # Gradient energy divided by centered energy is a Laplacian Rayleigh quotient.
    # Its derivative along the unquantized heat flow is -2 times spectral variance.
    z = forward(x[:1].astype(np.float64),"dct")[0]
    z[0,0] = 0
    s = np.sin(np.pi*np.arange(8)/16)**2
    lam = 4*(s[:,None]+s)
    def rayleigh(t):
        w = z**2*np.exp(-2*t*lam)
        return np.sum(w*lam)/w.sum()
    t = .8
    weights = z**2*np.exp(-2*t*lam)
    deriv = -2*np.sum(weights*(lam-rayleigh(t))**2)/weights.sum()
    np.testing.assert_allclose((rayleigh(t+1e-5)-rayleigh(t-1e-5))/2e-5,deriv,rtol=1e-7)
    smoothed = inverse(z*np.exp(-t*lam),"dct")
    pixel_energy = (np.sum(np.diff(smoothed,axis=0)**2)+np.sum(np.diff(smoothed,axis=1)**2))
    np.testing.assert_allclose(pixel_energy/np.sum((smoothed-smoothed.mean())**2),rayleigh(t))
    # Eight-bit forward process in evaluated CNN baseline training and test must agree.
    sys.path.insert(0,str(Path(__file__).resolve().parent/"train_component"))
    from neural_training import heat_views
    for rho in (0,.05,.10,.15,.20):
        np.testing.assert_array_equal(heat_views(x,rho),observe(x,rho,8))
    print("Matrix exponential, ideal inversion, focus derivative and train/eval checks passed.")


if __name__ == "__main__":
    main()
