"""Filter-Bank Task-Related Component Analysis (FBTRCA) classifier.

Original implementation by Ryan (colab.research.google.com/drive/1K30xQjg4hGGpdrbCor7qaIwLM5GHa7u8).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import signal


def class_to_freq_map(freq_to_class: dict[float, int]) -> dict[int, float]:
    """Invert freq→class mapping to class→freq."""
    return {v: k for k, v in freq_to_class.items()}


def corrcoef_1d(a: NDArray, b: NDArray, eps: float = 1e-12) -> float:
    """Pearson correlation between two 1-D arrays."""
    a = a - a.mean()
    b = b - b.mean()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    return float((a @ b) / denom)


def bandpass_sos(low: float, high: float, fs: float, order: int = 4) -> NDArray:
    """Second-order-sections Butterworth bandpass filter."""
    return signal.butter(order, [low, high], btype="bandpass", fs=fs, output="sos")


def apply_sos(X: NDArray, sos: NDArray) -> NDArray:
    """Zero-phase filter along the last axis."""
    return signal.sosfiltfilt(sos, X, axis=-1)


def trca_fit(X_class: NDArray, reg: float = 1e-6) -> tuple[NDArray, NDArray]:
    """
    Fit TRCA spatial filter and class template for one frequency.

    Parameters
    ----------
    X_class : (n_trials, n_ch, n_times)
    reg     : Tikhonov regularisation for Q.

    Returns
    -------
    w        : (n_ch,) spatial filter
    template : (n_ch, n_times) class mean
    """
    X_class = np.asarray(X_class, dtype=np.float64)
    n_trials, n_ch, _ = X_class.shape
    template = X_class.mean(axis=0)
    Xc = X_class - X_class.mean(axis=2, keepdims=True)

    Q = np.zeros((n_ch, n_ch), dtype=np.float64)
    for i in range(n_trials):
        Xi = Xc[i]
        Q += Xi @ Xi.T

    Z = Xc.sum(axis=0)
    S = Z @ Z.T - Q
    Q = Q + reg * np.eye(n_ch)
    A = np.linalg.solve(Q, S)
    eigvals, eigvecs = np.linalg.eig(A)
    w = np.real(eigvecs[:, np.argmax(np.real(eigvals))])
    w = w / (np.linalg.norm(w) + 1e-12)
    return w, template


def trca_score(epoch: NDArray, w: NDArray, template: NDArray) -> float:
    """Correlation of spatially filtered epoch with class template."""
    y  = w @ epoch
    yt = w @ template
    return corrcoef_1d(y, yt)


class FBTRCA:
    """Filter-Bank TRCA classifier for SSVEP.

    Parameters
    ----------
    sfreq        : Sample rate of the (resampled) EEG in Hz.
    filter_bands : List of (low, high) bandpass tuples for the filter bank.
    weight_exp   : Harmonic weighting exponent (band k gets weight 1/(k+1)^exp).
    trca_reg     : Tikhonov regularisation for the TRCA covariance matrix.
    """

    def __init__(
        self,
        sfreq: float,
        filter_bands: list[tuple[float, float]],
        weight_exp: float = 1.25,
        trca_reg: float = 1e-6,
    ) -> None:
        self.sfreq = sfreq
        self.filter_bands = filter_bands
        self.weight_exp = weight_exp
        self.trca_reg = trca_reg
        self.sos = [bandpass_sos(lo, hi, sfreq) for lo, hi in filter_bands]
        self.band_weights = np.array(
            [1 / ((i + 1) ** weight_exp) for i in range(len(filter_bands))],
            dtype=np.float64,
        )
        self.models: list[list[tuple[NDArray, NDArray]]] | None = None
        self.K: int | None = None

    def fit(self, X: NDArray, y: NDArray) -> "FBTRCA":
        """
        Fit TRCA spatial filters for each class and filter band.

        Parameters
        ----------
        X : (n_trials, n_ch, n_times) preprocessed EEG windows.
        y : (n_trials,) integer class labels.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=int)
        self.K = int(y.max()) + 1
        self.models = []
        for sos in self.sos:
            Xb = apply_sos(X, sos)
            band_models: list[tuple[NDArray, NDArray]] = []
            for k in range(self.K):
                Xk = Xb[y == k]
                if len(Xk) < 2:
                    raise ValueError(
                        f"Class {k} has <2 trials; TRCA needs multiple trials per class."
                    )
                w, templ = trca_fit(Xk, reg=self.trca_reg)
                band_models.append((w, templ))
            self.models.append(band_models)
        return self

    def predict_scores(self, epoch: NDArray) -> tuple[NDArray, NDArray]:
        """
        Compute fused FBTRCA scores for a single epoch.

        Parameters
        ----------
        epoch : (n_ch, n_times)

        Returns
        -------
        fused    : (K,) weighted sum of squared band correlations
        per_band : (n_bands, K) raw per-band correlations
        """
        epoch = np.asarray(epoch, dtype=np.float64)
        per_band = np.zeros((len(self.sos), self.K), dtype=np.float64)
        for bi, sos in enumerate(self.sos):
            eb = apply_sos(epoch, sos)
            for k in range(self.K):
                w, templ = self.models[bi][k]
                per_band[bi, k] = trca_score(eb, w, templ)
        fused = (self.band_weights[:, None] * (per_band ** 2)).sum(axis=0)
        return fused, per_band

    def predict(self, epoch: NDArray) -> tuple[int, NDArray]:
        """Return predicted class index and fused score vector."""
        fused, _ = self.predict_scores(epoch)
        return int(np.argmax(fused)), fused
