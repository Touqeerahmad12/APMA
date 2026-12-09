"""APMA: Adaptive Polyhedral Manifold Approximation for geometry-preserving
synthetic oversampling -- library, experiments and tests in a single file.

usage:
    python apma_suite.py all [--jobs 2] [--seeds 10] [--trials 10]
    python apma_suite.py fig1                 # Figure 1 (Theorems 1 and 3)
    python apma_suite.py fig2_3               # Figures 2 and 3
    python apma_suite.py fig5                 # Figure 5 (bar images)
    python apma_suite.py fig6                 # Figure 6 (refinement)
    python apma_suite.py fig7                 # Figure 7 and Table 2 (ablations)
    python apma_suite.py e2 [--jobs 2] [--seeds 10] [--plot-only]
    python apma_suite.py e6 [--trials 10] [--jobs -1] [--analyse-only]
    python apma_suite.py table5               # Table 5 (timing, single thread)
    python apma_suite.py tests [pytest args]  # the automated checks

The `all` command runs every figure/table/benchmark command and writes the E2
and E6 raw benchmark rows to results/apma_results.xlsx.
Set APMA_QUICK=1 for fewer seeds (smoke runs). Outputs are written to
paper/figures, results and results/tables next to this file.
"""
from __future__ import annotations

import os
import sys

# Table 5 is timed single-threaded; the BLAS thread count must be fixed
# before numpy is imported.
if len(sys.argv) > 1 and sys.argv[1] in ("table5", "all"):
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from matplotlib.ticker import LogLocator, NullFormatter  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.integrate import quad  # noqa: E402
from scipy.optimize import brentq, minimize, minimize_scalar  # noqa: E402
from sklearn.datasets import load_breast_cancer, load_digits, load_wine  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors  # noqa: E402
from sklearn.neural_network import MLPRegressor  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

try:
    import pytest
except ImportError:          # only needed for the `tests` command
    pytest = None


# ==========================================================================
# Intrinsic-dimension and noise-level estimators used by APMA
# ==========================================================================
def mle_dimension(X, k1=10, k2=20):
    """Levina & Bickel (2005) maximum-likelihood intrinsic dimension with the
    (k-2) normalisation and inverse averaging over points recommended by
    MacKay & Ghahramani, averaged over the neighbourhood sizes k1..k2."""
    X = np.asarray(X, dtype=float)
    N = len(X)
    k2 = int(min(k2, N - 1))
    k1 = int(min(k1, k2))
    if k2 < 3:
        return 1.0
    d, _ = NearestNeighbors(n_neighbors=k2 + 1).fit(X).kneighbors(X)
    d = np.maximum(d[:, 1:], 1e-300)
    ests = []
    for k in range(max(k1, 3), k2 + 1):
        s = np.log(d[:, k - 1:k] / d[:, :k - 1]).sum(1)      # sum_j log(T_k / T_j)
        inv = np.mean(s / (k - 2))                         # mean of 1 / m_k(x)
        if inv > 0:
            ests.append(1.0 / inv)
    return float(np.mean(ests)) if ests else 1.0


# A plain dict instead of functools.lru_cache: an lru_cache wrapper defined in
# __main__ cannot be unpickled by joblib's worker processes.
_MP_MEDIAN_CACHE: dict[float, float] = {}


def mp_median(beta: float) -> float:
    """Median of the Marchenko-Pastur law with ratio beta in (0, 1] (sigma = 1)."""
    beta = float(beta)
    if beta in _MP_MEDIAN_CACHE:
        return _MP_MEDIAN_CACHE[beta]
    lo, hi = (1 - np.sqrt(beta)) ** 2, (1 + np.sqrt(beta)) ** 2

    def dens(x):
        return np.sqrt(max((hi - x) * (x - lo), 0.0)) / (2 * np.pi * beta * x)

    def cdf(x):
        return quad(dens, lo, x, limit=200)[0]

    med = brentq(lambda x: cdf(x) - 0.5, lo + 1e-12, hi - 1e-12, xtol=1e-12)
    _MP_MEDIAN_CACHE[beta] = med
    return med


def gavish_donoho_sigma(X):
    """Noise level from the median singular value of the centred data matrix
    (Gavish & Donoho, 2014): sigma = median(s) / sqrt(max(N, n) * mu_beta)."""
    X = np.asarray(X, dtype=float)
    Xc = X - X.mean(0)
    N, n = Xc.shape
    s = np.linalg.svd(Xc, compute_uv=False)
    beta = min(N, n) / max(N, n)
    return float(np.median(s) / np.sqrt(max(N, n) * mp_median(round(beta, 10))))


# ==========================================================================
# Test manifolds with exact (or numerically exact) distance functions.
#
# Every manifold M is given as phi0(U) in a base space R^{d0}; it is placed in
# R^n with a fixed random orthonormal map Q (n x d0), so that
#
#     dist(x, M)^2 = |x - Q Q^T x|^2 + dist0(Q^T x)^2 .
#
# dist0 is in closed form for the circle, sphere, torus and flat; a 1-D
# minimisation (grid, bounded Brent, Newton polishing) for the Swiss roll,
# helix and planar spiral; a dense parameter grid followed by bounded
# L-BFGS-B for the bar images.
# ==========================================================================
TWO_PI = 2.0 * np.pi
EMBED_SEED = 20240611  # fixed seed of the random orthonormal maps Q


def random_orthonormal(n: int, d: int, seed: int = EMBED_SEED) -> np.ndarray:
    """Fixed random n x d matrix with orthonormal columns."""
    rng = np.random.default_rng(seed + 1000 * n + d)
    A = rng.standard_normal((n, d))
    Q, R = np.linalg.qr(A)
    return Q * np.sign(np.diag(R))


# --------------------------------------------------------------------------
# base class
# --------------------------------------------------------------------------
class Manifold:
    name = "manifold"
    k = 1          # intrinsic dimension
    d0 = 1         # dimension of the base space
    has_Q = True

    def __init__(self, n: int | None = None):
        self.n = self.d0 if n is None else int(n)
        if self.n < self.d0:
            raise ValueError("ambient dimension smaller than base dimension")
        self.Q = None if self.n == self.d0 or not self.has_Q else random_orthonormal(self.n, self.d0)
        self._scale = None

    # ---- to be implemented by subclasses ----
    def sample_params(self, N, rng):
        raise NotImplementedError

    def phi0(self, U):
        raise NotImplementedError

    def dist0(self, Y0):
        raise NotImplementedError

    # ---- generic ----
    def embed(self, Y0):
        Y0 = np.atleast_2d(Y0)
        return Y0 if self.Q is None else Y0 @ self.Q.T

    def phi(self, U):
        return self.embed(self.phi0(U))

    def sample(self, N, sigma=0.0, rng=None, return_params=False):
        rng = np.random.default_rng(rng)
        U = self.sample_params(N, rng)
        P = self.phi(U)
        X = P + sigma * rng.standard_normal(P.shape) if sigma > 0 else P.copy()
        if return_params:
            return X, P, U
        return X

    def dist(self, Y):
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        if self.Q is None:
            return self.dist0(Y)
        Z = Y @ self.Q
        perp = Y - Z @ self.Q.T
        return np.sqrt(np.sum(perp * perp, 1) + self.dist0(Z) ** 2)

    def rms_radius(self, n_ref=20000, seed=0):
        """RMS radius of a dense clean sample: the normalising length."""
        if self._scale is None:
            P = self.sample(n_ref, 0.0, rng=np.random.default_rng(seed))
            self._scale = float(np.sqrt(np.mean(np.sum((P - P.mean(0)) ** 2, 1))))
        return self._scale


# --------------------------------------------------------------------------
# curves: 1-D minimisation
# --------------------------------------------------------------------------
def _curve_dist(Y, c, dc, ddc, a, b, n_grid=4000):
    """Exact distance of the rows of Y to the curve c(t), t in [a, b].

    Grid search, bounded Brent around the best grid point, Newton polishing.
    """
    Y = np.atleast_2d(Y)
    tg = np.linspace(a, b, n_grid)
    Cg = c(tg)                                   # (n_grid, d)
    h = tg[1] - tg[0]
    out = np.empty(len(Y))
    cn = np.sum(Cg * Cg, 1)
    for s in range(0, len(Y), 512):
        Yb = Y[s:s + 512]
        D2 = np.sum(Yb * Yb, 1)[:, None] - 2 * Yb @ Cg.T + cn[None, :]
        j = np.argmin(D2, 1)
        for r, y in enumerate(Yb):
            t0 = tg[j[r]]
            lo, hi = max(a, t0 - 2 * h), min(b, t0 + 2 * h)
            f = lambda t: float(np.sum((y - c(np.array([t]))[0]) ** 2))
            t = minimize_scalar(f, bounds=(lo, hi), method="bounded",
                                options={"xatol": 1e-12}).x
            for _ in range(5):                   # Newton polishing
                e = y - c(np.array([t]))[0]
                d1 = dc(np.array([t]))[0]
                d2 = ddc(np.array([t]))[0]
                g = -2 * e @ d1
                H = 2 * (d1 @ d1 - e @ d2)
                if H <= 0:
                    break
                tn = min(max(t - g / H, a), b)
                if abs(tn - t) < 1e-15:
                    t = tn
                    break
                t = tn
            # endpoints
            cand = [t, a, b]
            out[s + r] = np.sqrt(min(f(tt) for tt in cand))
    return out


class Circle(Manifold):
    """Circle of radius R in arc-length parametrisation (k=1, d0=2)."""
    name, k, d0 = "circle", 1, 2

    def __init__(self, R=1.0, n=None):
        self.R = R
        super().__init__(n)

    def sample_params(self, N, rng):
        return rng.uniform(0, TWO_PI * self.R, (N, 1))

    def phi0(self, U):
        u = np.asarray(U).reshape(-1) / self.R
        return self.R * np.c_[np.cos(u), np.sin(u)]

    def dist0(self, Y0):
        return np.abs(np.linalg.norm(Y0, axis=1) - self.R)


class Sphere(Manifold):
    name, k, d0 = "sphere", 2, 3

    def __init__(self, R=1.0, n=None):
        self.R = R
        super().__init__(n)

    def sample_params(self, N, rng):
        z = rng.uniform(-1, 1, N)
        th = rng.uniform(0, TWO_PI, N)
        return np.c_[np.arccos(z), th]

    def phi0(self, U):
        a, b = U[:, 0], U[:, 1]
        return self.R * np.c_[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)]

    def dist0(self, Y0):
        return np.abs(np.linalg.norm(Y0, axis=1) - self.R)


class Flat(Manifold):
    """k-dimensional affine (linear) plane; points sampled in [-1, 1]^k."""
    name = "flat"

    def __init__(self, k=2, n=None):
        self.k = self.d0 = k
        super().__init__(n)

    def sample_params(self, N, rng):
        return rng.uniform(-1, 1, (N, self.k))

    def phi0(self, U):
        return np.asarray(U, dtype=float)

    def dist0(self, Y0):
        return np.zeros(len(Y0))


class Torus(Manifold):
    """Torus of radii (R, r) in R^3, angle chart (theta, phi)."""
    name, k, d0 = "torus", 2, 3

    def __init__(self, R=2.0, r=0.75, n=None):
        self.R, self.r = R, r
        super().__init__(n)

    def sample_params(self, N, rng):
        return rng.uniform(0, TWO_PI, (N, 2))

    def phi0(self, U):
        th, ph = U[:, 0], U[:, 1]
        w = self.R + self.r * np.cos(ph)
        return np.c_[w * np.cos(th), w * np.sin(th), self.r * np.sin(ph)]

    def dist0(self, Y0):
        rho = np.hypot(Y0[:, 0], Y0[:, 1])
        return np.abs(np.hypot(rho - self.R, Y0[:, 2]) - self.r)

    def second_derivative_norm(self, U, n_dir=181):
        """||D^2 phi(u)|| = sup_{|w|=1} |D^2 phi(u)[w,w]| for each row of U."""
        th, ph = U[:, 0], U[:, 1]
        R, r = self.R, self.r
        # components in the orthonormal frame (e_rho, e_theta, e_z)
        a = np.linspace(0, np.pi, n_dir)
        w1, w2 = np.cos(a)[None, :], np.sin(a)[None, :]
        cph, sph = np.cos(ph)[:, None], np.sin(ph)[:, None]
        v_rho = -(R + r * cph) * w1 ** 2 - r * cph * w2 ** 2
        v_th = -2 * r * sph * w1 * w2
        v_z = -r * sph * w2 ** 2
        return np.sqrt(v_rho ** 2 + v_th ** 2 + v_z ** 2).max(1)


class Helix(Manifold):
    """(cos t, sin t, c t), t in [0, 6 pi]."""
    name, k, d0 = "helix", 1, 3

    def __init__(self, n=None, pitch=0.15, t_range=(0.0, 6 * np.pi)):
        self.c, (self.a, self.b) = pitch, t_range
        super().__init__(n)

    def sample_params(self, N, rng):
        return rng.uniform(self.a, self.b, (N, 1))

    def _c(self, t):
        return np.c_[np.cos(t), np.sin(t), self.c * t]

    def _dc(self, t):
        return np.c_[-np.sin(t), np.cos(t), self.c * np.ones_like(t)]

    def _ddc(self, t):
        return np.c_[-np.cos(t), -np.sin(t), np.zeros_like(t)]

    def phi0(self, U):
        return self._c(np.asarray(U).reshape(-1))

    def dist0(self, Y0):
        return _curve_dist(Y0, self._c, self._dc, self._ddc, self.a, self.b)


class Spiral2D(Manifold):
    """Planar spiral (t cos t, t sin t), t in [3pi/2, 9pi/2] (Figure 2)."""
    name, k, d0 = "spiral", 1, 2

    def __init__(self, n=None, t_range=(1.5 * np.pi, 4.5 * np.pi)):
        self.a, self.b = t_range
        super().__init__(n)

    def sample_params(self, N, rng):
        return rng.uniform(self.a, self.b, (N, 1))

    @staticmethod
    def _c(t):
        return np.c_[t * np.cos(t), t * np.sin(t)]

    @staticmethod
    def _dc(t):
        return np.c_[np.cos(t) - t * np.sin(t), np.sin(t) + t * np.cos(t)]

    @staticmethod
    def _ddc(t):
        return np.c_[-2 * np.sin(t) - t * np.cos(t), 2 * np.cos(t) - t * np.sin(t)]

    def phi0(self, U):
        return self._c(np.asarray(U).reshape(-1))

    def dist0(self, Y0):
        return _curve_dist(Y0, self._c, self._dc, self._ddc, self.a, self.b)


class SwissRoll(Manifold):
    """(t cos t, h, t sin t), t in [3pi/2, 9pi/2], h in [0, 21]; chart (t, h)."""
    name, k, d0 = "swissroll", 2, 3

    def __init__(self, n=None, t_range=(1.5 * np.pi, 4.5 * np.pi), height=21.0):
        self.a, self.b = t_range
        self.H = height
        super().__init__(n)

    def sample_params(self, N, rng):
        return np.c_[rng.uniform(self.a, self.b, N), rng.uniform(0, self.H, N)]

    def phi0(self, U):
        t, h = U[:, 0], U[:, 1]
        return np.c_[t * np.cos(t), h, t * np.sin(t)]

    def dist0(self, Y0):
        dh = Y0[:, 1] - np.clip(Y0[:, 1], 0.0, self.H)
        dsp = _curve_dist(Y0[:, [0, 2]], Spiral2D._c, Spiral2D._dc, Spiral2D._ddc,
                          self.a, self.b)
        return np.sqrt(dh ** 2 + dsp ** 2)

    @staticmethod
    def second_derivative_norm(U):
        """||D^2 phi(u)|| for the (t, h) chart = sqrt(4 + t^2)."""
        return np.sqrt(4.0 + U[:, 0] ** 2)


class Bars(Manifold):
    """32 x 32 images of a Gaussian-profile bar with rotation theta in [0, pi)
    and shift s in [-smax, smax] pixels (k = 2, n = 1024)."""
    name, k = "bars", 2
    has_Q = False

    def __init__(self, width=2.0, size=32, smax=4.0, n_theta=120, n_shift=41):
        self.width, self.size, self.smax = width, size, smax
        self.d0 = size * size
        super().__init__(None)
        c = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size]
        self.px = (xx.ravel() - c).astype(float)
        self.py = (yy.ravel() - c).astype(float)
        th = np.linspace(0, np.pi, n_theta + 1)
        sh = np.linspace(-smax, smax, n_shift)
        T, S = np.meshgrid(th, sh, indexing="ij")
        self.grid = np.c_[T.ravel(), S.ravel()]
        self.G = self.phi0(self.grid)
        self.Gn = np.sum(self.G ** 2, 1)

    def sample_params(self, N, rng):
        return np.c_[rng.uniform(0, np.pi, N), rng.uniform(-self.smax, self.smax, N)]

    def phi0(self, U):
        U = np.atleast_2d(U)
        th, s = U[:, :1], U[:, 1:2]
        d = self.px[None, :] * np.cos(th) + self.py[None, :] * np.sin(th) - s
        return np.exp(-d ** 2 / (2 * self.width ** 2))

    def _fg(self, p, y):
        th, s = p
        ct, st = np.cos(th), np.sin(th)
        d = self.px * ct + self.py * st - s
        img = np.exp(-d ** 2 / (2 * self.width ** 2))
        e = y - img
        dimg = img * (-d / self.width ** 2)
        g_th = dimg * (-self.px * st + self.py * ct)
        g_s = -dimg
        return float(e @ e), np.array([-2 * e @ g_th, -2 * e @ g_s])

    def dist0(self, Y0):
        Y0 = np.atleast_2d(Y0)
        out = np.empty(len(Y0))
        bounds = [(0.0, np.pi), (-self.smax, self.smax)]
        for s0 in range(0, len(Y0), 256):
            Yb = Y0[s0:s0 + 256]
            D2 = np.sum(Yb ** 2, 1)[:, None] - 2 * Yb @ self.G.T + self.Gn[None, :]
            order = np.argsort(D2, 1)[:, :3]
            for r, y in enumerate(Yb):
                best = np.inf
                starts = [self.grid[j] for j in order[r]]
                for st in list(starts):          # wrap-around twin theta=0 <-> pi
                    if st[0] < 0.1 or st[0] > np.pi - 0.1:
                        tw = st[0] + np.pi if st[0] < np.pi / 2 else st[0] - np.pi
                        starts.append(np.array([np.clip(tw, 0.0, np.pi), -st[1]]))
                for p0 in starts:
                    res = minimize(self._fg, p0, args=(y,), jac=True, method="L-BFGS-B",
                                   bounds=bounds, options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 200})
                    best = min(best, res.fun)
                out[s0 + r] = np.sqrt(max(best, 0.0))
        return out


# --------------------------------------------------------------------------
# registry of the seven evaluation settings (Section 6)
# --------------------------------------------------------------------------
def e2_settings():
    """(label, manifold, sigma) for the seven E2 manifolds."""
    return [
        ("Swiss roll $\\mathbb{R}^3$", "SwissRoll R3", SwissRoll(), 0.0),
        ("Helix $\\mathbb{R}^3$", "Helix R3", Helix(), 0.05),
        ("Bars $\\mathbb{R}^{1024}$", "Bars R1024", Bars(), 0.0),
        ("Torus $\\mathbb{R}^{30}$", "Torus R30", Torus(n=30), 0.05),
        ("Swiss roll $\\mathbb{R}^{50}$", "SwissRoll R50", SwissRoll(n=50), 0.3),
        ("Helix $\\mathbb{R}^{30}$", "Helix R30", Helix(n=30), 0.05),
        ("Bars $\\mathbb{R}^{1024}$", "Bars R1024 noisy", Bars(), 0.03),
    ]


# ==========================================================================
# Fidelity and coverage (Section 3)
# ==========================================================================
def normalised_error(manifold, Y):
    """dist(y, M) / RMS radius of a dense clean sample, for each row of Y."""
    return manifold.dist(Y) / manifold.rms_radius()


def _nn_dist(R, A):
    return NearestNeighbors(n_neighbors=1).fit(A).kneighbors(R)[0][:, 0]


def coverage_gain(R, X, Y, scale=1.0):
    """cov = mean_r [dist(r, X) - dist(r, X u Y)], normalised by `scale`."""
    dX = _nn_dist(R, X)
    dXY = np.minimum(dX, _nn_dist(R, Y))
    return float(np.mean(dX - dXY) / scale)


# ==========================================================================
# Baseline oversamplers: SMOTE-k, Simplex-5, PCA-MOS, DAE-MOS.
#
# All generators share the interface
#     g = Gen(...).fit(X);  Y = g.sample(m, rng)
# ==========================================================================
def _knn(X, k):
    k = int(min(k, len(X) - 1))
    _, idx = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    return idx[:, 1:]


class SMOTE:
    """y = x_a + delta (x_b - x_a), x_b uniform among the k nearest minority
    neighbours of the anchor x_a (Chawla et al., 2002)."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X):
        self.X = np.asarray(X, dtype=float)
        self.nn = _knn(self.X, self.k)
        return self

    def sample(self, m, rng=None):
        rng = np.random.default_rng(rng)
        a = rng.integers(len(self.X), size=m)
        b = self.nn[a, rng.integers(self.nn.shape[1], size=m)]
        d = rng.uniform(0, 1, (m, 1))
        return self.X[a] + d * (self.X[b] - self.X[a])


class Simplex5:
    """Anchor plus two of its five ambient nearest neighbours, Dirichlet(1)
    weights (simplified variant inspired by Simplicial SMOTE)."""

    def __init__(self, n_neighbors=5, n_vertices=2, alpha=1.0):
        self.kn, self.nv, self.alpha = n_neighbors, n_vertices, alpha

    def fit(self, X):
        self.X = np.asarray(X, dtype=float)
        self.nn = _knn(self.X, self.kn)
        return self

    def sample(self, m, rng=None):
        rng = np.random.default_rng(rng)
        kk = self.nn.shape[1]
        nv = min(self.nv, kk)
        out = np.empty((m, self.X.shape[1]))
        a = rng.integers(len(self.X), size=m)
        lam = rng.dirichlet(self.alpha * np.ones(nv + 1), size=m)
        for i in range(m):
            sel = rng.choice(kk, size=nv, replace=False)
            V = np.r_[a[i], self.nn[a[i], sel]]
            out[i] = lam[i] @ self.X[V]
        return out


class PCAMOS:
    """PCA manifold oversampling (Bellinger et al., 2018, Sec. 4.3.1):
    components explaining 90% of the variance; a training point is projected
    to the latent space, perturbed by N(0, (beta * sd_j)^2) per component and
    mapped back."""

    def __init__(self, var=0.90, beta=0.25):
        self.var, self.beta = var, beta

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mu = X.mean(0)
        _, s, Vt = np.linalg.svd(X - self.mu, full_matrices=False)
        ev = s ** 2
        frac = np.cumsum(ev) / max(ev.sum(), 1e-300)
        q = int(np.searchsorted(frac, self.var) + 1)
        q = min(q, len(s))
        self.V = Vt[:q]
        self.Z = (X - self.mu) @ self.V.T
        self.sd = self.Z.std(0, ddof=1) if len(X) > 1 else np.ones(q)
        return self

    def sample(self, m, rng=None):
        rng = np.random.default_rng(rng)
        a = rng.integers(len(self.Z), size=m)
        Z = self.Z[a] + self.beta * self.sd * rng.standard_normal((m, len(self.sd)))
        return self.mu + Z @ self.V


class DAEMOS:
    """Denoising-autoencoder manifold oversampling (Bellinger et al., 2018,
    Alg. 1): one sigmoid hidden layer whose width is chosen from `widths` by
    clean reconstruction error; training noise 0.1, sampling noise 0.2,
    inputs scaled to [-1, 1]."""

    def __init__(self, widths=(5, 15, 30), train_noise=0.1, sample_noise=0.2,
                 n_copies=10, max_iter=300, random_state=0):
        self.widths, self.tn, self.sn = tuple(widths), train_noise, sample_noise
        self.n_copies, self.max_iter, self.rs = n_copies, max_iter, random_state

    def _scale(self, X):
        return 2 * (X - self.lo) / self.rng_ - 1

    def _unscale(self, Z):
        return (Z + 1) / 2 * self.rng_ + self.lo

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.lo = X.min(0)
        self.rng_ = np.maximum(X.max(0) - self.lo, 1e-12)
        Z = self._scale(X)
        rng = np.random.default_rng(self.rs)
        Zt = np.repeat(Z, self.n_copies, 0)
        Zn = Zt + self.tn * rng.standard_normal(Zt.shape)
        best = (np.inf, None)
        for w in self.widths:
            net = MLPRegressor(hidden_layer_sizes=(w,), activation="logistic",
                               solver="adam", learning_rate_init=1e-2,
                               max_iter=self.max_iter, random_state=self.rs)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                net.fit(Zn, Zt)
            err = np.mean((net.predict(Z) - Z) ** 2)
            if err < best[0]:
                best = (err, net)
        self.net = best[1]
        self.width = self.net.hidden_layer_sizes[0]
        self.Z = Z
        return self

    def sample(self, m, rng=None):
        rng = np.random.default_rng(rng)
        a = rng.integers(len(self.Z), size=m)
        Zn = self.Z[a] + self.sn * rng.standard_normal((m, self.Z.shape[1]))
        return self._unscale(self.net.predict(Zn).reshape(m, -1))


# ==========================================================================
# APMA: Adaptive Polyhedral Manifold Approximation (Algorithm 1)
# ==========================================================================
def flatness_indicator(P, k, sigma_hat, r_norm=None, correct=True):
    """rho_j of Eq. (5) for the point set P, plus (c, U, max residual)."""
    p, n = P.shape
    c = P.mean(0)
    C = P - c
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    U = Vt[:k].T                                   # n x k
    R = C - (C @ U) @ U.T
    res2 = np.sum(R * R, 1)
    ms = res2.mean()
    if correct:
        ms = ms - sigma_hat ** 2 * (n - k) * (p - 1) / p
    r = np.sqrt(np.mean(np.sum(C * C, 1))) if r_norm is None else r_norm
    rho = 0.0 if r <= 0 else np.sqrt(max(ms, 0.0)) / r
    return rho, c, U, float(np.sqrt(res2.max()))


class APMA:
    """Adaptive Polyhedral Manifold Approximation.

    Parameters
    ----------
    tol : tolerance tau on the flatness indicator (default 0.1).
    n_min : minimum leaf size (default max(k + 2, 4)).
    n_loc : number of in-leaf nearest neighbours for local simplices (5).
    alpha : Dirichlet parameter (1).
    k : local dimension; None -> round(MLE), clipped to [1, N-2].
    sigma : 'auto' -> Gavish-Donoho estimate if N >= 50 and n >= 20, else 0;
            a float -> used as sigma_hat (0 = no correction, true value = oracle).
    project : project local simplices onto the leaf flat (ablation: False).
    simplex : 'local' (default) or 'random' (random in-leaf vertices; ablation).
    criterion : 'leaf' (Eq. 5) or 'global' (uncorrected residual relative to
                the RMS radius of the whole sample; ablation).
    """

    def __init__(self, tol=0.1, n_min=None, n_loc=5, alpha=1.0, k=None,
                 sigma="auto", project=True, simplex="local", criterion="leaf",
                 sigma_min_N=50, sigma_min_n=20):
        self.tol, self.n_min, self.n_loc, self.alpha = tol, n_min, n_loc, alpha
        self.k_in, self.sigma_in = k, sigma
        self.project, self.simplex, self.criterion = project, simplex, criterion
        self.sigma_min_N, self.sigma_min_n = sigma_min_N, sigma_min_n

    # ------------------------------------------------------------------ fit
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.X = X
        N, n = X.shape
        if self.k_in is None:
            k = int(round(mle_dimension(X)))
        else:
            k = int(self.k_in)
        self.k = int(np.clip(k, 1, max(N - 2, 1)))
        if isinstance(self.sigma_in, str):
            self.sigma_hat = (gavish_donoho_sigma(X)
                              if (N >= self.sigma_min_N and n >= self.sigma_min_n) else 0.0)
        else:
            self.sigma_hat = float(self.sigma_in)
        nmin = max(self.k + 2, 4) if self.n_min is None else int(self.n_min)
        self.nmin = nmin
        r_root = np.sqrt(np.mean(np.sum((X - X.mean(0)) ** 2, 1)))

        self.leaves = []
        stack = [(np.arange(N), 0)]
        while stack:
            idx, d = stack.pop()
            P = X[idx]
            if self.criterion == "global":
                rho, c, U, emax = flatness_indicator(P, self.k, 0.0, r_norm=r_root, correct=False)
            else:
                rho, c, U, emax = flatness_indicator(P, self.k, self.sigma_hat)
            if rho > self.tol and len(idx) >= 2 * nmin:
                proj = (P - c) @ U[:, 0]
                order = np.argsort(proj, kind="stable")
                h = len(idx) // 2
                stack.append((idx[order[:h]], d + 1))
                stack.append((idx[order[h:]], d + 1))
            else:
                self.leaves.append(dict(idx=idx, c=c, U=U, rho=rho, depth=d,
                                        certified=bool(rho <= self.tol), eps_max=emax))
        # global nearest neighbour (fallback edges)
        _, nn = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(X)
        self.nn1 = nn[:, 1]
        # in-leaf neighbour lists of certified leaves
        for L in self.leaves:
            p = len(L["idx"])
            if L["certified"] and p >= 2:
                q = min(self.n_loc, p - 1)
                _, li = NearestNeighbors(n_neighbors=q + 1).fit(X[L["idx"]]).kneighbors(X[L["idx"]])
                L["nbrs"] = li[:, 1:]
            elif L["certified"]:
                L["certified"] = False          # a single point cannot span a simplex
        self.depth = max(L["depth"] for L in self.leaves)
        return self

    @property
    def n_leaves(self):
        return len(self.leaves)

    @property
    def frac_certified(self):
        return float(np.mean([L["certified"] for L in self.leaves]))

    # --------------------------------------------------------------- sample
    def sample(self, m, rng=None, return_info=False):
        rng = np.random.default_rng(rng)
        X = self.X
        N = len(X)
        sizes = np.array([len(L["idx"]) for L in self.leaves])
        mj = rng.multinomial(m, sizes / N)
        out, leaf_id, cert = [], [], []
        for j, (L, mm) in enumerate(zip(self.leaves, mj)):
            if mm == 0:
                continue
            idx = L["idx"]
            p = len(idx)
            if L["certified"]:
                Y = np.empty((mm, X.shape[1]))
                for s in range(mm):
                    if self.simplex == "random":
                        V = rng.choice(p, size=min(self.k + 1, p), replace=False)
                    else:
                        a = rng.integers(p)
                        nb = L["nbrs"][a]
                        kk = min(self.k, len(nb))
                        V = np.r_[a, rng.choice(nb, size=kk, replace=False)]
                    lam = rng.dirichlet(self.alpha * np.ones(len(V)))
                    Y[s] = lam @ X[idx[V]]
                if self.project:
                    C = Y - L["c"]
                    Y = L["c"] + (C @ L["U"]) @ L["U"].T
            else:
                a = idx[rng.integers(p, size=mm)]
                b = self.nn1[a]
                d = rng.uniform(0, 1, (mm, 1))
                Y = X[a] + d * (X[b] - X[a])
            out.append(Y)
            leaf_id.append(np.full(mm, j))
            cert.append(np.full(mm, L["certified"]))
        Y = np.vstack(out)
        perm = rng.permutation(len(Y))
        Y = Y[perm]
        if return_info:
            return Y, np.concatenate(leaf_id)[perm], np.concatenate(cert)[perm]
        return Y


METHODS = ["SMOTE-1", "SMOTE-5", "Simplex-5", "PCA-MOS", "DAE-MOS", "APMA"]


def make_generator(name, seed=0, **kw):
    """Factory for the six fidelity-benchmark generators."""
    if name == "SMOTE-1":
        return SMOTE(k=1)
    if name == "SMOTE-5":
        return SMOTE(k=5)
    if name == "Simplex-5":
        return Simplex5()
    if name == "PCA-MOS":
        return PCAMOS()
    if name == "DAE-MOS":
        return DAEMOS(random_state=seed, **kw)
    if name == "APMA":
        return APMA(**kw)
    raise ValueError(name)


# ==========================================================================
# Shared paths, plotting style and helpers for the experiments
# ==========================================================================
ROOT = Path(__file__).resolve().parent

FIG = ROOT / "paper" / "figures"
RES = ROOT / "results"
TAB = RES / "tables"
for p in (FIG, RES, TAB):
    p.mkdir(parents=True, exist_ok=True)

QUICK = os.environ.get("APMA_QUICK", "0") == "1"   # fewer seeds for smoke runs

COLORS = {
    "APMA": "#1f6fd1", "SMOTE-1": "#e8743b", "SMOTE-5": "#19a979",
    "Simplex-5": "#f2b134", "PCA-MOS": "#945ecf", "DAE-MOS": "#d6457a",
    "APMA (oracle σ)": "#1f6fd1",
}
MARKERS = {"APMA": "o", "SMOTE-1": "s", "SMOTE-5": "^", "Simplex-5": "D",
           "PCA-MOS": "v", "DAE-MOS": "P"}

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 9,
    "axes.labelsize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "axes.grid": True, "grid.alpha": 0.3,
    "savefig.bbox": "tight", "savefig.dpi": 300, "mathtext.fontset": "cm",
})


def savefig(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf")


def fmt(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# ==========================================================================
# Figure 1: verification of Theorem 1 (sharpness, order 2) and Theorem 3
# (noise floor of interpolation)
# ==========================================================================
# ---------------------------------------------------------------- (a) circle
def panel_a(ax):
    R = 1.0
    ell = np.logspace(-3, np.log10(np.pi), 30)
    exact = R * (1 - np.cos(ell / (2 * R)))
    bound = ell ** 2 / (8 * R)
    ax.loglog(ell, bound, "k-", lw=1, label=r"bound $\ell^2/(8R)$")
    ax.loglog(ell, exact, "o", mfc="none", color=COLORS["APMA"], ms=4,
              label=r"exact $R(1-\cos\frac{\ell}{2R})$")
    ax.set_xlabel(r"chart (arc-length) diameter $\ell$")
    ax.set_ylabel("max distance to circle")
    ax.set_title("(a) circle: sharpness")
    ax.legend(loc="upper left")
    return float(exact[0] / bound[0])


# ------------------------------------------------------- (b) observed order
def random_simplices(M, h, nv, n_s, rng):
    """n_s random simplices with nv vertices of chart diameter <= h."""
    if isinstance(M, SwissRoll):
        lo = np.array([M.a, 0.0]) + h
        hi = np.array([M.b, M.H]) - h
        U0 = rng.uniform(lo, hi, (n_s, 2))
    else:
        U0 = rng.uniform(0, 2 * np.pi, (n_s, 2))
    # vertices in the disc of radius h/2 around U0 -> diameter <= h
    r = (h / 2) * np.sqrt(rng.uniform(0, 1, (n_s, nv)))
    a = rng.uniform(0, 2 * np.pi, (n_s, nv))
    U = U0[:, None, :] + np.stack([r * np.cos(a), r * np.sin(a)], -1)
    lam = rng.dirichlet(np.ones(nv), size=n_s)
    return U, lam


def panel_b(ax, n_s=4000):
    rng = np.random.default_rng(1)
    hs = np.logspace(-2.3, -0.2, 12)
    out, max_ratio = {}, 0.0
    cases = [("Swiss roll", SwissRoll(), "#e8743b"), ("torus", Torus(), "#1f6fd1")]
    for name, M, col in cases:
        for nv, ls, mk in [(2, "-", "o"), (3, "--", "^")]:
            md = []
            for h in hs:
                U, lam = random_simplices(M, h, nv, n_s, rng)
                P = M.phi0(U.reshape(-1, 2)).reshape(n_s, nv, -1)
                y = np.einsum("sv,svd->sd", lam, P)
                d = M.dist0(y)
                ubar = np.einsum("sv,svd->sd", lam, U)
                spread = np.einsum("sv,sv->s", lam, np.sum((U - ubar[:, None]) ** 2, -1))
                if isinstance(M, SwissRoll):
                    M2 = M.second_derivative_norm(U.reshape(-1, 2)).reshape(n_s, nv).max(1)
                else:
                    # ||D^2 phi|| depends on phi only: sup over the phi-range of K
                    g = np.linspace(0, 1, 9)
                    ph = U[:, :, 1].min(1)[:, None] + g[None, :] * np.ptp(U[:, :, 1], 1)[:, None]
                    pts = np.c_[np.zeros(ph.size), ph.ravel()]
                    M2 = M.second_derivative_norm(pts).reshape(n_s, len(g)).max(1)
                bound = M2 / 2 * spread
                max_ratio = max(max_ratio, float(np.max(d / bound)))
                md.append(d.max())
            md = np.array(md)
            order = float(np.polyfit(np.log(hs), np.log(md), 1)[0])
            lab = f"{name}, {'edges' if nv == 2 else 'triangles'}"
            out[lab] = order
            ax.loglog(hs, md, ls, marker=mk, color=col, ms=3, lw=1, label=lab)
    # slope triangle
    x0, y0 = hs[3], 1e-5
    ax.plot([x0, x0 * 3, x0 * 3, x0], [y0, y0, y0 * 9, y0], "k-", lw=0.6)
    ax.text(x0 * 3.2, y0 * 3, "2", fontsize=7)
    ax.set_xlabel("chart diameter $h$")
    ax.set_ylabel("max distance (measured)")
    ax.set_title("(b) observed order 2")
    ax.legend(loc="upper left")
    return out, max_ratio


# ------------------------------------------------------- (c) noise floor
def panel_c(ax, reps=10):
    ns = [5, 10, 20, 30, 50, 100, 200, 400]
    k, N, sigma, m = 2, 200, 0.05, 300
    res = {key: [] for key in ["SMOTE-1", "SMOTE-5", "APMA", "APMA (oracle σ)"]}
    for n in ns:
        M = Flat(k=k, n=n)
        acc = {key: [] for key in res}
        for r in range(reps):
            rng = np.random.default_rng(1000 * n + r)
            X = M.sample(N, sigma, rng)
            gens = {"SMOTE-1": SMOTE(1), "SMOTE-5": SMOTE(5), "APMA": APMA(),
                    "APMA (oracle σ)": APMA(sigma=sigma)}
            for key, g in gens.items():
                Y = g.fit(X).sample(m, rng)
                acc[key].append(np.mean(M.dist(Y) ** 2))
        for key in res:
            res[key].append(float(np.sqrt(np.mean(acc[key]))))
    pred = sigma * np.sqrt(2 * (np.array(ns) - k) / 3)
    ax.loglog(ns, pred, "k-", lw=1, label=r"$\sigma\sqrt{2(n-k)/3}$ (Thm 3)")
    sty = {"SMOTE-1": ("s", "-", "none"), "SMOTE-5": ("^", ":", "none"),
           "APMA": ("o", "-", None), "APMA (oracle σ)": ("o", ":", None)}
    cols = {"SMOTE-1": "#e8743b", "SMOTE-5": "#19a979", "APMA": "#1f6fd1",
            "APMA (oracle σ)": "#1f6fd1"}
    for key, v in res.items():
        mk, ls, mfc = sty[key]
        ax.loglog(ns, v, ls, marker=mk, color=cols[key], ms=3, lw=1, mfc=mfc,
                  label=key.replace("σ", r"$\sigma$"))
    ax.set_xlabel("ambient dimension $n$")
    ax.set_ylabel(r"RMS distance to flat $\mathcal{M}$")
    ax.set_title("(c) interpolation noise floor")
    ax.legend(loc="upper left")
    ratio = np.array(res["SMOTE-1"]) / pred
    return dict(ns=ns, pred=pred.tolist(), **res,
                smote1_ratio_min=float(ratio.min()), smote1_ratio_max=float(ratio.max()))


def main_fig1():
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    r_a = panel_a(axs[0])
    orders, max_ratio = panel_b(axs[1], n_s=1000 if QUICK else 4000)
    r_c = panel_c(axs[2], reps=2 if QUICK else 10)
    fig.tight_layout()
    savefig(fig, "fig1_verification")
    summary = {"circle_ratio_at_1e-3": r_a, "orders": orders, "thm1_max_ratio": max_ratio, "noise": r_c}
    (RES / "fig1_verification.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "noise"}, indent=2))
    print("SMOTE-1 / prediction ratio: %.3f-%.3f" % (r_c["smote1_ratio_min"], r_c["smote1_ratio_max"]))
    print("n=400: SMOTE-1 %.3f, APMA %.3f" % (r_c["SMOTE-1"][-1], r_c["APMA"][-1]))


# ==========================================================================
# Figure 2 (spiral in R^2) and Figure 3 (clean Swiss roll in R^3)
# ==========================================================================
def figure2(seed=3):
    M = Spiral2D()
    rng = np.random.default_rng(seed)
    X = M.sample(36, 0.0, rng)
    scale = M.rms_radius()
    t = np.linspace(M.a, M.b, 600)
    curve = M.phi0(t[:, None])

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    # (a) SMOTE-5 chords
    ax = axs[0]
    ax.plot(curve[:, 0], curve[:, 1], color="0.8", lw=4, zorder=0)
    nn = _knn(X, 5)
    for i in range(len(X)):
        for j in nn[i]:
            ax.plot(*X[[i, j]].T, color=COLORS["SMOTE-5"], lw=0.6, alpha=0.8, zorder=1)
    ax.scatter(*X.T, s=12, facecolor="white", edgecolor="k", lw=0.8, zorder=3)
    ax.set_title("(a) SMOTE-5: kNN chords")
    ax.text(0.5, -0.04, "chords short-circuit across layers", transform=ax.transAxes,
            ha="center", va="top", fontsize=6, color="0.4")

    # (b) APMA certified flat pieces
    ax = axs[1]
    g = APMA(k=1, tol=0.15).fit(X)
    ax.plot(curve[:, 0], curve[:, 1], color="0.8", lw=4, zorder=0)
    ncert = 0
    for L in g.leaves:
        P = X[L["idx"]]
        if L["certified"]:
            ncert += 1
            s = (P - L["c"]) @ L["U"][:, 0]
            seg = L["c"] + np.outer([s.min(), s.max()], L["U"][:, 0])
            ax.plot(*seg.T, color=COLORS["APMA"], lw=2.2, zorder=2)
    ax.scatter(*X.T, s=12, facecolor="white", edgecolor="k", lw=0.8, zorder=3)
    ax.set_title(f"(b) APMA: {ncert}/{g.n_leaves} leaves certified")
    ax.text(0.5, -0.04, r"blue: certified flat pieces of $\mathcal{M}_h$", transform=ax.transAxes,
            ha="center", va="top", fontsize=6, color="0.4")
    for a in axs[:2]:
        a.set_aspect("equal")
        a.axis("off")

    # (c) histogram
    ax = axs[2]
    ys = SMOTE(5).fit(X).sample(400, rng)
    ya = g.sample(400, rng)
    es, ea = M.dist(ys) / scale, M.dist(ya) / scale
    bins = np.logspace(-5, 0, 40)
    ax.hist(np.maximum(ea, 1e-5), bins=bins, color=COLORS["APMA"], alpha=0.35,
            label=f"APMA (p95={np.percentile(ea, 95):.3f})")
    ax.hist(np.maximum(es, 1e-5), bins=bins, histtype="step", ls="-.", lw=1.5,
            color=COLORS["SMOTE-5"], label=f"SMOTE-5 (p95={np.percentile(es, 95):.3f})")
    ax.set_xscale("log")
    ax.set_xlabel(r"normalised distance to $\mathcal{M}$")
    ax.set_ylabel("synthetic samples")
    ax.set_title("(c) off-manifold error")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False)
    fig.tight_layout()
    savefig(fig, "fig2_spiral")
    return dict(certified=ncert, leaves=g.n_leaves, p95_smote5=float(np.percentile(es, 95)),
                p95_apma=float(np.percentile(ea, 95)))


def figure3(seed=7):
    M = SwissRoll()
    rng = np.random.default_rng(seed)
    X = M.sample(50, 0.0, rng)
    scale = M.rms_radius()
    names = ["SMOTE-5", "Simplex-5", "PCA-MOS", "DAE-MOS", "APMA"]
    fig = plt.figure(figsize=(7.2, 1.7))
    out = {}
    for i, name in enumerate(names):
        ax = fig.add_subplot(1, 5, i + 1, projection="3d")
        Y = make_generator(name, seed=seed).fit(X).sample(400, rng)
        e = M.dist(Y) / scale
        far = e > 0.05
        out[name] = float(far.mean())
        ax.scatter(*Y[~far].T, s=2, color=COLORS[name], alpha=0.7)
        ax.scatter(*Y[far].T, s=6, marker="x", color="red", lw=0.6)
        ax.scatter(*X.T, s=8, facecolor="white", edgecolor="k", lw=0.5)
        ax.set_title(f"{name}: {100 * far.mean():.0f}% far", fontsize=7)
        ax.view_init(elev=15, azim=-70)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    fig.subplots_adjust(left=0, right=1, wspace=0.0)
    savefig(fig, "fig3_swissroll")
    return out


def main_fig2_fig3():
    r2 = figure2()
    r3 = figure3()
    (RES / "fig2_fig3.json").write_text(json.dumps(dict(fig2=r2, fig3_far_fraction=r3), indent=2))
    print(r2, r3)


# ==========================================================================
# Figure 5: noisy bar-image manifold in R^1024, N = 400
# ==========================================================================
def main_fig5():
    M = Bars()
    rng = np.random.default_rng(5)
    X = M.sample(400, 0.03, rng)
    scale = M.rms_radius()
    rows = [("training (noisy)", X[rng.choice(len(X), 8, replace=False)]),
            ("SMOTE-5", SMOTE(5).fit(X).sample(8, rng)),
            ("APMA", APMA().fit(X).sample(8, rng))]
    fig, axs = plt.subplots(3, 8, figsize=(7.2, 3.1))
    for r, (name, imgs) in enumerate(rows):
        d = M.dist(imgs) / scale
        for c in range(8):
            ax = axs[r, c]
            ax.imshow(imgs[c].reshape(32, 32), cmap="gray", vmin=-0.1, vmax=1.1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            ax.set_title(f"{d[c]:.3f}", fontsize=6, pad=2)
        axs[r, 0].set_ylabel(name, fontsize=7)
    fig.suptitle(r"Bar-image manifold in $\mathbb{R}^{1024}$ ($k=2$, pixel noise $\sigma=0.03$, $N=400$); "
                 "numbers: normalised distance to clean manifold", fontsize=7)
    fig.tight_layout()
    savefig(fig, "fig5_bars")


# ==========================================================================
# Figure 6: refinement / convergence (a), error vs N under noise (b),
# error vs cost (c)
# ==========================================================================
def leaf_chart_diameter(U):
    from scipy.spatial.distance import pdist
    return float(pdist(U).max()) if len(U) > 1 else 0.0


def refinement(N=1600, m=3000, seed=0):
    M = SwissRoll()
    rng = np.random.default_rng(seed)
    X, P, U = M.sample(N, 0.0, rng, return_params=True)
    scale = M.rms_radius()
    tols = np.geomspace(0.5, 0.025, 9)
    out = []
    for tol in tols:
        times = []
        for rep in range(6):                         # 1 warm-up + 5 timed
            t0 = time.perf_counter()
            g = APMA(k=2, sigma=0.0, tol=tol).fit(X)
            times.append(time.perf_counter() - t0)
        Y, leaf, cert = g.sample(m, np.random.default_rng(seed + 1), return_info=True)
        d = M.dist(Y)
        e = d / scale
        diam = {j: leaf_chart_diameter(U[L["idx"]]) for j, L in enumerate(g.leaves) if L["certified"]}
        # Corollary 5: dist <= M2/2 h_j^2 + eps_max_j
        ratios = []
        for j, L in enumerate(g.leaves):
            sel = (leaf == j) & cert
            if not sel.any():
                continue
            M2 = float(M.second_derivative_norm(U[L["idx"]]).max())
            bound = M2 / 2 * diam[j] ** 2 + L["eps_max"]
            ratios.append(float((d[sel] / bound).max()))
        out.append(dict(tol=float(tol), leaves=g.n_leaves, fit_ms=1e3 * float(np.median(times[1:])),
                        mean_cert=float(e[cert].mean()) if cert.any() else np.nan,
                        p95_cert=float(np.percentile(e[cert], 95)) if cert.any() else np.nan,
                        mean_all=float(e.mean()), frac_cert_samples=float(cert.mean()),
                        mean_diam=float(np.mean(list(diam.values()))) if diam else np.nan,
                        cor5_max_ratio=max(ratios) if ratios else np.nan))
    return out


def noisy_vs_N(seeds=5):
    Ns = [100, 200, 400, 800, 1600, 3200]
    cases = [("torus $\\mathbb{R}^{30}$", Torus(n=30), 0.05, "-"),
             ("Swiss roll $\\mathbb{R}^{50}$", SwissRoll(n=50), 0.3, "--")]
    res = {}
    for name, M, sigma, ls in cases:
        scale = M.rms_radius()
        for meth in ["APMA", "SMOTE-1", "SMOTE-5"]:
            v = []
            for N in Ns:
                e = []
                for s in range(seeds):
                    rng = np.random.default_rng(1000 * N + s)
                    X = M.sample(N, sigma, rng)
                    g = {"APMA": APMA(), "SMOTE-1": SMOTE(1), "SMOTE-5": SMOTE(5)}[meth].fit(X)
                    e.append(np.mean(M.dist(g.sample(300, rng))) / scale)
                v.append(float(np.mean(e)))
            res[(name, meth)] = v
    return Ns, cases, res


def main_fig6():
    ref = refinement()
    Ns, cases, res = noisy_vs_N(seeds=2 if QUICK else 5)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
    # (a)
    ax = axs[0]
    h = np.array([r["mean_diam"] for r in ref])
    mc = np.array([r["mean_cert"] for r in ref])
    pc = np.array([r["p95_cert"] for r in ref])
    ok = np.isfinite(h) & np.isfinite(mc)
    order = float(np.polyfit(np.log(h[ok]), np.log(mc[ok]), 1)[0])
    ax.loglog(h, mc, "o-", color=COLORS["APMA"], ms=3, lw=1, label="mean")
    ax.loglog(h, pc, "s--", color=COLORS["APMA"], ms=3, lw=1, mfc="none", label="95th pct.")
    ax.annotate(f"tol={ref[0]['tol']:g}", (h[0], mc[0]), fontsize=6)
    ax.annotate(f"tol={ref[-1]['tol']:g}", (h[-1], mc[-1]), fontsize=6)
    ax.set_xlabel(r"mean chart diameter of certified leaves $\bar h$")
    ax.set_ylabel("normalised off-manifold error")
    ax.set_title("(a) refinement, clean Swiss roll")
    ax.legend()
    # (b)
    ax = axs[1]
    for name, M, sigma, ls in cases:
        for meth, mk in [("APMA", "o"), ("SMOTE-1", "s"), ("SMOTE-5", "^")]:
            ax.semilogx(Ns, res[(name, meth)], ls, marker=mk, color=COLORS[meth], ms=3, lw=1,
                        label=meth if ls == "-" else None)
    ax.plot([], [], "k-", label=cases[0][0]); ax.plot([], [], "k--", label=cases[1][0])
    ax.set_xlabel("minority sample size $N$")
    ax.set_ylabel("normalised off-manifold error")
    ax.set_title("(b) noisy data: error vs. $N$")
    ax.legend(fontsize=6)
    # (c)
    ax = axs[2]
    t = [r["fit_ms"] for r in ref]
    ea = [r["mean_all"] for r in ref]
    ax.loglog(t, ea, "o-", color=COLORS["APMA"], ms=3, lw=1)
    for r in ref:
        ax.annotate(str(r["leaves"]), (r["fit_ms"], r["mean_all"]), fontsize=6,
                    xytext=(2, 3), textcoords="offset points")
    ax.set_xlabel("fit time [ms] (median of 5)")
    ax.set_ylabel("normalised off-manifold error")
    ax.set_title("(c) error vs. cost (#leaves)")
    fig.tight_layout()
    savefig(fig, "fig6_refinement")
    summary = dict(refinement=ref, observed_order=order,
                   cor5_max_ratio=float(np.nanmax([r["cor5_max_ratio"] for r in ref])),
                   noisy={f"{k[0]}|{k[1]}": v for k, v in res.items()}, Ns=Ns)
    (RES / "fig6_refinement.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(dict(order=order, cor5=summary["cor5_max_ratio"],
                          ref=[(r["tol"], r["leaves"], round(r["mean_cert"], 4), round(r["frac_cert_samples"], 2),
                                round(r["fit_ms"], 1)) for r in ref]), indent=1))


# ==========================================================================
# Figure 7 (sensitivity to tau, n_min) and Table 2 (ablations)
# ==========================================================================
TOLS = [0.03, 0.05, 0.1, 0.2, 0.3, 0.5]
NMINS = [4, 6, 10, 16]
SEEDS = 2 if QUICK else 5


def cases():
    return {"sr": ("SwissRoll $\\mathbb{R}^{50}$", SwissRoll(n=50), 0.3, 200),
            "bars": ("Bars $\\mathbb{R}^{1024}$", Bars(), 0.0, 100)}


def data(key, seed):
    label, M, sigma, N = cases()[key]
    rng = np.random.default_rng(500 + seed)
    X = M.sample(N, sigma, rng)
    R = M.sample(1500, 0.0, np.random.default_rng(900 + seed))
    return M, sigma, X, R


def evaluate(key, seed, gen):
    M, sigma, X, R = data(key, seed)
    scale = M.rms_radius()
    g = gen(sigma).fit(X)
    Y = g.sample(300, np.random.default_rng(700 + seed))
    out = dict(err=float(np.mean(M.dist(Y)) / scale), cov=coverage_gain(R, X, Y, scale))
    if isinstance(g, APMA):
        out.update(cert=g.frac_certified, k=g.k)
    return out


VARIANTS = {
    "SMOTE-1": lambda s: SMOTE(1),
    "SMOTE-5": lambda s: SMOTE(5),
    "APMA default ($\\hat\\sigma$ MP, $\\hat k$ MLE)": lambda s: APMA(),
    "$\\sigma=0$ (no correction)": lambda s: APMA(sigma=0.0),
    "oracle $\\sigma$": lambda s: APMA(sigma=s),
    "no projection": lambda s: APMA(project=False),
    "random leaf simplices": lambda s: APMA(simplex="random"),
    "global criterion (tol $=0.05$)": lambda s: APMA(criterion="global", tol=0.05),
    "fixed $k=1$": lambda s: APMA(k=1),
    "fixed $k=2$": lambda s: APMA(k=2),
    "fixed $k=3$": lambda s: APMA(k=3),
    "fixed $k=4$": lambda s: APMA(k=4),
}


def grid_job(key, tol, nmin, seed):
    return (key, tol, nmin, seed, evaluate(key, seed, lambda s: APMA(tol=tol, n_min=nmin)))


def abl_job(key, name, seed):
    return (key, name, seed, evaluate(key, seed, VARIANTS[name]))


def main_fig7():
    jobs = [(k, t, n, s) for k in ("sr", "bars") for t in TOLS for n in NMINS for s in range(SEEDS)]
    G = Parallel(n_jobs=-1)(delayed(grid_job)(*j) for j in jobs)
    grid = {}
    for key, t, n, s, r in G:
        grid.setdefault((key, t, n), []).append((r["err"], r["cov"]))
    A = Parallel(n_jobs=-1)(delayed(abl_job)(k, v, s) for k in ("sr", "bars") for v in VARIANTS for s in range(SEEDS))
    abl = {}
    for key, name, s, r in A:
        abl.setdefault((key, name), []).append(r)

    # ---------------- Figure 7
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for c, key in enumerate(["sr", "bars"]):
        label = cases()[key][0]
        for q, qname in enumerate(["off-manifold error", "coverage gain"]):
            ax = axs[2 * c + q]
            Z = np.array([[np.mean(grid[(key, t, n)], 0)[q] for t in TOLS] for n in NMINS])
            ax.imshow(Z, cmap="viridis_r" if q == 0 else "viridis", aspect="auto")
            for i in range(len(NMINS)):
                for j in range(len(TOLS)):
                    ax.text(j, i, f"{Z[i, j]:.3f}", ha="center", va="center", fontsize=4.5,
                            color="w" if (Z[i, j] - Z.min()) / (np.ptp(Z) + 1e-12) < 0.5 else "k")
            ax.set_xticks(range(len(TOLS)), [f"{t:g}" for t in TOLS], fontsize=5)
            ax.set_yticks(range(len(NMINS)), [str(n) for n in NMINS], fontsize=5)
            ax.grid(False)
            ax.set_xlabel("tol", fontsize=6)
            if q == 0:
                ax.set_ylabel("nmin", fontsize=6)
                s5 = np.mean([r["err"] for r in abl[(key, "SMOTE-5")]])
                ax.set_title(f"{label}: {qname}\n(SMOTE-5: {s5:.3f})", fontsize=6)
            else:
                ax.set_title(f"{label}: {qname}", fontsize=6)
    fig.tight_layout()
    savefig(fig, "fig7_sensitivity")

    # ---------------- Table 2
    lines = []
    for name in VARIANTS:
        cells = []
        for key in ("sr", "bars"):
            rr = abl[(key, name)]
            e, cv = np.mean([r["err"] for r in rr]), np.mean([r["cov"] for r in rr])
            if "cert" in rr[0]:
                ce, k = np.mean([r["cert"] for r in rr]), np.mean([r["k"] for r in rr])
                cells += [f"{e:.3f}", f"{cv:.3f}", f"{ce:.2f}", f"{k:.1f}"]
            else:
                cells += [f"{e:.3f}", f"{cv:.3f}", "--", "--"]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
        if name == "SMOTE-5":
            lines.append(r"\midrule")
    body = "\n".join(lines)
    (TAB / "table2_body.tex").write_text(body + "\n")
    print(body)
    (RES / "fig7_table2.json").write_text(json.dumps(
        {f"{k[0]}|{k[1]}": v for k, v in abl.items()}, indent=1))


# ==========================================================================
# E2: fidelity / coverage benchmark (Table 1, Figure 4)
# ==========================================================================
NS = [25, 100, 400]
M_SYN, N_REF = 300, 1500


def run_one(si, N, seed):
    label, key, M, sigma = e2_settings()[si]
    rng = np.random.default_rng(10_000 * si + 100 * N + seed)
    X = M.sample(N, sigma, rng)
    R = M.sample(N_REF, 0.0, np.random.default_rng(99_000 + si * 10 + seed))
    scale = M.rms_radius()
    rows = []
    for name in METHODS:
        if name == "DAE-MOS" and M.n >= 1024 and N >= 400:
            continue                                   # not run (budget)
        t0 = time.perf_counter()
        g = make_generator(name, seed=seed).fit(X)
        Y = g.sample(M_SYN, rng)
        t1 = time.perf_counter()
        err = float(np.mean(M.dist(Y)) / scale)
        cov = coverage_gain(R, X, Y, scale)
        rows.append(dict(setting=key, sigma=sigma, N=N, seed=seed, method=name,
                         err=err, cov=cov, time=t1 - t0))
    return rows


def make_table(rows):
    settings = e2_settings()
    agg = {}
    for r in rows:
        agg.setdefault((r["setting"], r["N"], r["method"]), []).append((r["err"], r["cov"]))
    lines = []
    n_best, n_dom = 0, 0
    for si, (label, key, M, sigma) in enumerate(settings):
        for j, N in enumerate(NS):
            vals = {}
            for m in METHODS:
                v = agg.get((key, N, m))
                vals[m] = None if v is None else np.mean(v, 0)
            errs = {m: v[0] for m, v in vals.items() if v is not None}
            best = min(errs, key=lambda m: round(errs[m], 3))
            if best == "APMA":
                n_best += 1
            a = vals["APMA"]
            if all(a[0] < vals[s][0] and a[1] > vals[s][1] for s in ("SMOTE-1", "SMOTE-5")):
                n_dom += 1
            cells = []
            for m in METHODS:
                v = vals[m]
                if v is None:
                    cells.append("--")
                    continue
                e = f"{v[0]:.3f}"
                if round(v[0], 3) == round(errs[best], 3):
                    e = f"\\textbf{{{e}}}"
                cells.append(f"{e}\\,({v[1]:.3f})")
            head = (f"{label} & {sigma:g} & " if j == 0 else " & & ")
            lines.append(head + f"{N} & " + " & ".join(cells) + r" \\")
        if si < len(settings) - 1:
            lines.append(r"\addlinespace")
    body = "\n".join(lines)
    (TAB / "table1_body.tex").write_text(body + "\n")
    (TAB / "table1_counts.tex").write_text(
        f"\\newcommand{{\\ApmaBest}}{{{n_best}}}\n\\newcommand{{\\ApmaDominates}}{{{n_dom}}}\n")
    print(body)
    print(f"APMA best in {n_best} of 21; dominates SMOTE-1 and SMOTE-5 in {n_dom}")
    return agg


def make_figure(agg):
    settings = e2_settings()
    fig, axs = plt.subplots(3, 7, figsize=(7.2, 4.4))
    for c, (label, key, M, sigma) in enumerate(settings):
        for r, N in enumerate(NS):
            ax = axs[r, c]
            for m in METHODS:
                v = agg.get((key, N, m))
                if v is None:
                    continue
                e, cv = np.mean(v, 0)
                ax.scatter(e, cv, marker=MARKERS[m], color=COLORS[m], s=18,
                           edgecolor="k" if m == "APMA" else "none", lw=0.4, zorder=3 if m == "APMA" else 2)
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.xaxis.set_major_locator(LogLocator(base=10, numticks=4))
            ax.margins(x=0.25, y=0.15)
            ax.tick_params(labelsize=5)
            if r == 0:
                ax.set_title(label.replace("$\\mathbb{R}", "$\\mathbb{R}") + (" noisy" if "noisy" in key else ""), fontsize=6)
            if c == 0:
                ax.set_ylabel(f"N={N}\ncoverage gain", fontsize=6)
            if r == 2:
                ax.set_xlabel("off-manifold error", fontsize=6)
    handles = [plt.Line2D([], [], ls="", marker=MARKERS[m], color=COLORS[m], label=m) for m in METHODS]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    savefig(fig, "fig4_fidelity_coverage")


def main_e2(argv=None):
    ap = argparse.ArgumentParser(prog=f"{Path(sys.argv[0]).name} e2")
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--seeds", type=int, default=2 if QUICK else 10)
    ap.add_argument("--plot-only", action="store_true", help="rebuild table/figure from results/e2_fidelity.csv")
    a = ap.parse_args(argv)
    if a.plot_only:
        with open(RES / "e2_fidelity.csv") as f:
            rows = [dict(r, N=int(r["N"]), err=float(r["err"]), cov=float(r["cov"])) for r in csv.DictReader(f)]
        make_figure(make_table(rows))
        return
    tasks = [(si, N, s) for si in range(7) for N in NS for s in range(a.seeds)]
    t0 = time.time()
    out = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_one)(*t) for t in tasks)
    rows = [r for rr in out for r in rr]
    with open(RES / "e2_fidelity.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows in {time.time() - t0:.0f}s")
    agg = make_table(rows)
    make_figure(agg)


# ==========================================================================
# E6: downstream classification benchmark (Table 3, Table 4, Figure 8)
# ==========================================================================
E6_METHODS = ["None", "ROS", "SMOTE-1", "SMOTE-5", "B-SMOTE", "SMOTE-Tomek",
              "Simplex-5", "PCA-MOS", "DAE-MOS", "APMA"]
CLASSIFIERS = ["SVM", "kNN", "LR", "DT"]
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031,
       9: 3.102, 10: 3.164}   # Nemenyi q_0.05 (Demsar, 2006)


# ------------------------------------------------------------------ tasks
def load_tasks():
    """name -> (X_min, X_maj)."""
    T = {}
    d = load_digits()
    for c in range(10):
        T[f"digits-{c}"] = (d.data[d.target == c], d.data[d.target != c])
    b = load_breast_cancer()                      # 0 = malignant
    T["breast-cancer"] = (b.data[b.target == 0], b.data[b.target == 1])
    w = load_wine()
    for c in range(3):
        T[f"wine-{c}"] = (w.data[w.target == c], w.data[w.target != c])
    # spirals-R50: minority Swiss roll; majority = roll shifted radially by pi
    rng = np.random.default_rng(12345)
    M = SwissRoll(n=50)
    Xmin = M.sample(400, 0.3, rng)
    t = rng.uniform(M.a, M.b, 2000)
    h = rng.uniform(0, M.H, 2000)
    P0 = np.c_[(t + np.pi) * np.cos(t), h, (t + np.pi) * np.sin(t)]
    Xmaj = M.embed(P0) + 0.3 * rng.standard_normal((2000, 50))
    T["spirals-R50"] = (Xmin, Xmaj)
    # bars-width: width 1.6 (minority) vs 2.2 (majority), pixel noise 0.05
    T["bars-width"] = (Bars(width=1.6).sample(400, 0.05, rng), Bars(width=2.2).sample(2000, 0.05, rng))
    return T


def split(Xmin, Xmaj, n_min, n_maj, rng):
    pi, pj = rng.permutation(len(Xmin)), rng.permutation(len(Xmaj))
    tr = (Xmin[pi[:n_min]], Xmaj[pj[:n_maj]])
    te = (Xmin[pi[n_min:]], Xmaj[pj[n_maj:]])
    return tr, te


def oversample(method, Xmin, Xmaj, seed):
    """Returns (X, y) balanced to parity (y = 1 minority)."""
    m = len(Xmaj) - len(Xmin)
    X = np.vstack([Xmin, Xmaj])
    y = np.r_[np.ones(len(Xmin)), np.zeros(len(Xmaj))].astype(int)
    if method == "None" or m <= 0:
        return X, y
    if method in ("ROS", "B-SMOTE", "SMOTE-Tomek"):
        from imblearn.combine import SMOTETomek
        from imblearn.over_sampling import BorderlineSMOTE, RandomOverSampler
        s = {"ROS": RandomOverSampler(random_state=seed),
             "B-SMOTE": BorderlineSMOTE(random_state=seed),
             "SMOTE-Tomek": SMOTETomek(random_state=seed)}[method]
        return s.fit_resample(X, y)
    g = {"SMOTE-1": SMOTE(1), "SMOTE-5": SMOTE(5), "Simplex-5": Simplex5(),
         "PCA-MOS": PCAMOS(), "DAE-MOS": DAEMOS(random_state=seed), "APMA": APMA()}[method]
    Y = g.fit(Xmin).sample(m, np.random.default_rng(seed))
    return np.vstack([X, Y]), np.r_[y, np.ones(m, int)]


def classifiers(seed):
    return {"SVM": SVC(kernel="rbf", gamma="scale"),
            "kNN": KNeighborsClassifier(n_neighbors=5),
            "LR": LogisticRegression(max_iter=2000),
            "DT": DecisionTreeClassifier(random_state=seed)}


def score(clf, X):
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return clf.predict_proba(X)[:, 1]


def run_trial(protocol, task, Xmin, Xmaj, trial):
    seed = 1000 * trial + (0 if protocol == "A" else 500)
    rng = np.random.default_rng(seed + hash(task) % 997)
    if protocol == "A":
        n_min, n_maj = 25, min(250, len(Xmaj) // 2)
    else:
        n_min, n_maj = 100, 1000
    (tmin, tmaj), (smin, smaj) = split(Xmin, Xmaj, n_min, n_maj, rng)
    sc = StandardScaler().fit(np.vstack([tmin, tmaj]))
    tmin, tmaj = sc.transform(tmin), sc.transform(tmaj)
    Xte = sc.transform(np.vstack([smin, smaj]))
    yte = np.r_[np.ones(len(smin)), np.zeros(len(smaj))]
    rows = []
    for meth in E6_METHODS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Xtr, ytr = oversample(meth, tmin, tmaj, seed)
            for cname, clf in classifiers(seed).items():
                clf.fit(Xtr, ytr)
                rows.append(dict(protocol=protocol, task=task, trial=trial, method=meth,
                                 classifier=cname, auc=roc_auc_score(yte, score(clf, Xte))))
    return rows


# --------------------------------------------------------------- analysis
def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def analyse(rows, protocol):
    R = [r for r in rows if r["protocol"] == protocol]
    tasks = sorted({r["task"] for r in R})
    A = np.zeros((len(tasks), len(E6_METHODS)))
    for i, t in enumerate(tasks):
        for j, m in enumerate(E6_METHODS):
            A[i, j] = np.mean([r["auc"] for r in R if r["task"] == t and r["method"] == m])
    ranks = np.vstack([stats.rankdata(-a) for a in A])
    N, k = A.shape
    Rj = ranks.mean(0)
    chi2 = 12 * N / (k * (k + 1)) * (np.sum(Rj ** 2) - k * (k + 1) ** 2 / 4)
    FF = (N - 1) * chi2 / (N * (k - 1) - chi2)
    pFF = float(stats.f.sf(FF, k - 1, (k - 1) * (N - 1)))
    CD = Q05[k] * np.sqrt(k * (k + 1) / (6 * N))
    ia = E6_METHODS.index("APMA")
    others = [m for m in E6_METHODS if m != "APMA"]
    pw = []
    for m in others:
        j = E6_METHODS.index(m)
        d = A[:, ia] - A[:, j]
        p = stats.wilcoxon(A[:, ia], A[:, j]).pvalue if np.any(d != 0) else 1.0
        pw.append(p)
    ph = holm(pw)
    comp = {m: dict(p=float(p), p_holm=float(q),
                    wins=int(np.sum(A[:, ia] > A[:, E6_METHODS.index(m)])),
                    losses=int(np.sum(A[:, ia] < A[:, E6_METHODS.index(m)])))
            for m, p, q in zip(others, pw, ph)}
    per_clf = {m: {c: float(np.mean([r["auc"] for r in R if r["method"] == m and r["classifier"] == c]))
                   for c in CLASSIFIERS} for m in E6_METHODS}
    dig = [i for i, t in enumerate(tasks) if t.startswith("digits")]
    s5 = E6_METHODS.index("SMOTE-5")
    return dict(tasks=tasks, auc=A.mean(0).tolist(), rank=Rj.tolist(), pFF=pFF, CD=float(CD),
                comparisons=comp, per_classifier=per_clf,
                delta_vs_smote5=dict(zip(tasks, (A[:, ia] - A[:, s5]).tolist())),
                digits_mean_abs_delta=float(np.mean(np.abs(A[dig, ia] - A[dig, s5]))) if dig else None,
                n_tasks=N)


def write_tables(SA, SB):
    lines = []
    for j, m in enumerate(E6_METHODS):
        lines.append(f"{m} & {SA['auc'][j]:.4f} & {SA['rank'][j]:.2f} & {SB['auc'][j]:.4f} & {SB['rank'][j]:.2f} \\\\")
    lines.append(r"\midrule")
    lines.append(f"Friedman $p$ (Iman--Davenport) & \\multicolumn{{2}}{{c}}{{{SA['pFF']:.2g}}} & "
                 f"\\multicolumn{{2}}{{c}}{{{SB['pFF']:.2g}}} \\\\")
    lines.append(f"Nemenyi CD ($\\alpha=0.05$) & \\multicolumn{{2}}{{c}}{{{SA['CD']:.2f}}} & "
                 f"\\multicolumn{{2}}{{c}}{{{SB['CD']:.2f}}} \\\\")
    (TAB / "table3_body.tex").write_text("\n".join(lines) + "\n")
    sel = ["None", "SMOTE-1", "SMOTE-5", "B-SMOTE", "DAE-MOS", "APMA"]
    lines = []
    for P, S in (("A", SA), ("B", SB)):
        for i, m in enumerate(sel):
            v = S["per_classifier"][m]
            lines.append((P if i == 0 else "") + f" & {m} & " + " & ".join(f"{v[c]:.4f}" for c in CLASSIFIERS) + r" \\")
        if P == "A":
            lines.append(r"\midrule")
    (TAB / "table4_body.tex").write_text("\n".join(lines) + "\n")


def figure(SA, SB):
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for ax, S, lab in ((axs[0], SA, "(a) protocol A"), (axs[1], SB, "(b) protocol B")):
        r = np.array(S["rank"])
        o = np.argsort(r)[::-1]
        ax.axvspan(r.min(), r.min() + S["CD"], color="#1f6fd1", alpha=0.12)
        ax.scatter(r[o], range(len(o)), color=["#1f6fd1" if E6_METHODS[i] == "APMA" else "0.3" for i in o], s=14, zorder=3)
        ax.set_yticks(range(len(o)), [E6_METHODS[i] for i in o], fontsize=6)
        ax.set_xlim(1, 9)
        ax.set_xlabel("mean rank (lower is better)")
        ax.set_title(f"{lab}: {S['n_tasks']} tasks, CD={S['CD']:.2f}", fontsize=7)
    ax = axs[2]
    items = [(f"A:{t}", d) for t, d in SA["delta_vs_smote5"].items()] + \
            [(f"B:{t}", d) for t, d in SB["delta_vs_smote5"].items()]
    items.sort(key=lambda x: x[1], reverse=True)
    ax.barh(range(len(items)), [d for _, d in items],
            color=["#d6457a" if d < 0 else "#19a979" for _, d in items])
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=4.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(r"$\Delta$AUC (APMA $-$ SMOTE-5), mean of 4 classifiers", fontsize=6)
    ax.set_title("(c) per-task difference", fontsize=7)
    fig.tight_layout()
    savefig(fig, "fig8_classification")


def main_e6(argv=None):
    ap = argparse.ArgumentParser(prog=f"{Path(sys.argv[0]).name} e6")
    ap.add_argument("--trials", type=int, default=2 if QUICK else 10)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--analyse-only", action="store_true")
    a = ap.parse_args(argv)
    out_csv = RES / "e6_classification.csv"
    if not a.analyse_only:
        T = load_tasks()
        jobs = []
        for task, (Xmin, Xmaj) in T.items():
            for tr in range(a.trials):
                jobs.append(("A", task, Xmin, Xmaj, tr))
                if len(Xmin) > 100 and len(Xmaj) > 1000:
                    jobs.append(("B", task, Xmin, Xmaj, tr))
        t0 = time.time()
        res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_trial)(*j) for j in jobs)
        rows = [r for rr in res for r in rr]
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"{len(rows)} rows in {time.time() - t0:.0f}s")
    with open(out_csv) as f:
        rows = [dict(r, auc=float(r["auc"]), trial=int(r["trial"])) for r in csv.DictReader(f)]
    SA, SB = analyse(rows, "A"), analyse(rows, "B")
    write_tables(SA, SB)
    figure(SA, SB)
    (RES / "e6_stats.json").write_text(json.dumps(dict(A=SA, B=SB), indent=1))
    for P, S in (("A", SA), ("B", SB)):
        print(f"Protocol {P}: pFF={S['pFF']:.2g}, CD={S['CD']:.2f}")
        for m, r, au in zip(E6_METHODS, S["rank"], S["auc"]):
            print(f"  {m:12s} AUC={au:.4f} rank={r:.2f}")
        c = S["comparisons"]
        print("  APMA vs SMOTE-5:", c["SMOTE-5"], " vs PCA-MOS:", c["PCA-MOS"])
        if S["digits_mean_abs_delta"] is not None:
            print("  digits mean |dAUC| vs SMOTE-5: %.4f" % S["digits_mean_abs_delta"])


def _excel_value(value):
    if value == "":
        return None
    try:
        return int(value)
    except ValueError:
        try:
            return float(value)
        except ValueError:
            return value


def write_excel_results(output_path=RES / "apma_results.xlsx", source_dir=RES):
    from openpyxl import Workbook

    output_path = Path(output_path)
    source_dir = Path(source_dir)
    sheets = [
        ("E2 fidelity", source_dir / "e2_fidelity.csv"),
        ("E6 classification", source_dir / "e6_classification.csv"),
    ]
    workbook = Workbook()
    workbook.remove(workbook.active)
    for sheet_name, csv_path in sheets:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Cannot create Excel workbook: missing {csv_path}")
        with csv_path.open(newline="", encoding="utf-8-sig") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                raise ValueError(f"Cannot create Excel workbook: {csv_path} has no header")
            sheet = workbook.create_sheet(sheet_name)
            sheet.append(reader.fieldnames)
            row_count = 0
            for row in reader:
                sheet.append([_excel_value(row.get(column, "")) for column in reader.fieldnames])
                row_count += 1
            if row_count == 0:
                raise ValueError(f"Cannot create Excel workbook: {csv_path} has no result rows")
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
    output_path.parent.mkdir(parents=True, exist_ok=True)
    workbook.save(output_path)
    workbook.close()
    print(f"Wrote Excel results to {output_path}")


# ==========================================================================
# Table 5: wall-clock time for fit + generation of N samples (single thread)
# ==========================================================================
GRID = [(50, 50), (100, 50), (200, 50), (400, 50), (800, 50), (1600, 50), (3200, 50),
        (400, 10), (400, 30), (400, 100), (400, 300), (400, 1000)]
REPEATS = 3 if QUICK else 7


def timeit(make, X, m, rng):
    def once():
        t0 = time.perf_counter()
        make().fit(X).sample(m, rng)
        return 1e3 * (time.perf_counter() - t0)
    once()                                            # discarded warm-up
    t = np.array([once() for _ in range(REPEATS)])
    return float(np.median(t)), float(np.percentile(t, 25)), float(np.percentile(t, 75))


def main_table5():
    out, lines = [], []
    for N, n in GRID:
        rng = np.random.default_rng(N + n)
        X = Torus(n=n).sample(N, 0.05, rng)
        gens = {"SMOTE-5": lambda: SMOTE(5), "PCA-MOS": lambda: PCAMOS(), "APMA": lambda: APMA(),
                "DAE-MOS": lambda: DAEMOS(widths=(15,))}
        row = dict(N=N, n=n)
        cells = []
        for name, mk in gens.items():
            if name == "DAE-MOS" and (N > 800 or n > 300):
                row[name] = None
                cells.append("--")
                continue
            med, q1, q3 = timeit(mk, X, N, rng)
            row[name] = (med, q1, q3)
            cells.append(f"{med:.1f} [{q1:.1f}, {q3:.1f}]")
        out.append(row)
        lines.append(f"{N} & {n} & " + " & ".join(cells) + r" \\")
        print(lines[-1], flush=True)
    (TAB / "table5_body.tex").write_text("\n".join(lines) + "\n")
    Ns = np.array([r["N"] for r in out if r["n"] == 50])
    ta = np.array([r["APMA"][0] for r in out if r["n"] == 50])
    expo = float(np.polyfit(np.log(Ns), np.log(ta), 1)[0])
    print("empirical exponent of APMA time in N at n=50: %.2f" % expo)
    (RES / "table5_timing.json").write_text(json.dumps(dict(rows=out, apma_exponent=expo), indent=1))


def _positive_int(value):
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a positive integer") from exc
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def main_all(argv=None):
    ap = argparse.ArgumentParser(prog=f"{Path(sys.argv[0]).name} all")
    ap.add_argument("--jobs", type=int, default=-1, help="parallel workers for e2 and e6")
    ap.add_argument("--seeds", type=_positive_int, default=2 if QUICK else 10)
    ap.add_argument("--trials", type=_positive_int, default=2 if QUICK else 10)
    args = ap.parse_args(argv)
    try:
        import openpyxl  # noqa: F401
    except ImportError as exc:
        raise SystemExit("The `all` command requires openpyxl; install it with: python -m pip install openpyxl") from exc

    steps = [
        ("Figure 1", main_fig1),
        ("Figures 2 and 3", main_fig2_fig3),
        ("Figure 5", main_fig5),
        ("Figure 6", main_fig6),
        ("Figure 7 and Table 2", main_fig7),
        ("E2 fidelity benchmark", lambda: main_e2(
            ["--jobs", str(args.jobs), "--seeds", str(args.seeds)])),
        ("E6 classification benchmark", lambda: main_e6(
            ["--jobs", str(args.jobs), "--trials", str(args.trials)])),
        ("Table 5 timing benchmark", main_table5),
    ]
    for label, run in steps:
        print(f"\n=== {label} ===", flush=True)
        run()
    write_excel_results()


# ==========================================================================
# 18 automated checks against exact solutions and the proved identities.
#
# run: python apma_suite.py tests      (or: python -m pytest -q apma_suite.py)
# ==========================================================================
RNG = np.random.default_rng(0)
CASES = [Circle(n=10), Sphere(n=20), Torus(n=30), SwissRoll(), SwissRoll(n=50),
         Helix(), Helix(n=30), Spiral2D()]


# 1-8: zero distance on M and exact normal offsets for every analytic manifold
def test_zero_and_normal_offset(M):
    X, P, U = M.sample(40, 0.0, np.random.default_rng(1), return_params=True)
    assert np.max(M.dist(P)) < 1e-9
    if M.Q is not None:                           # offset orthogonal to the span of Q
        v = np.random.default_rng(2).standard_normal(M.n)
        v -= M.Q @ (M.Q.T @ v)
        v /= np.linalg.norm(v)
        assert np.allclose(M.dist(P + 0.37 * v), 0.37, atol=1e-9)


if pytest is not None:
    test_zero_and_normal_offset = pytest.mark.parametrize(
        "M", CASES, ids=lambda M: f"{M.name}-R{M.n}")(test_zero_and_normal_offset)


# 9: bar images: zero distance on M and an exact offset in the normal direction
def test_bars_zero_and_offset():
    M = Bars()
    X, P, U = M.sample(10, 0.0, np.random.default_rng(3), return_params=True)
    assert np.max(M.dist(P)) < 1e-6
    # normal direction: remove the tangent components (two partial derivatives)
    u = U[0]
    e = 1e-6
    T = np.c_[(M.phi0(u + [e, 0]) - M.phi0(u - [e, 0]))[0] / (2 * e),
              (M.phi0(u + [0, e]) - M.phi0(u - [0, e]))[0] / (2 * e)]
    v = np.random.default_rng(4).standard_normal(M.n)
    Qt, _ = np.linalg.qr(T)
    v -= Qt @ (Qt.T @ v)
    v *= 1e-3 / np.linalg.norm(v)
    assert abs(M.dist(P[:1] + v)[0] - 1e-3) < 1e-6


# 10: Theorem 1 sharp constant on the circle
def test_theorem1_sharpness_circle():
    R, ell = 1.0, 1e-3
    exact = R * (1 - np.cos(ell / (2 * R)))
    assert abs(exact / (ell ** 2 / (8 * R)) - 1) < 1e-6


# 11: Theorem 1 bound holds for random simplices on the Swiss roll
def test_theorem1_bound_swissroll():
    M = SwissRoll()
    rng = np.random.default_rng(5)
    for _ in range(500):
        u0 = rng.uniform([M.a + 1, 1], [M.b - 1, M.H - 1])
        U = u0 + rng.uniform(-0.3, 0.3, (3, 2))
        lam = rng.dirichlet(np.ones(3))
        y = lam @ M.phi0(U)
        ub = lam @ U
        bound = M.second_derivative_norm(U).max() / 2 * lam @ np.sum((U - ub) ** 2, 1)
        assert M.dist0(y[None])[0] <= bound * (1 + 1e-9)


# 12: Theorem 3 noise floor for SMOTE on a flat
def test_theorem3_noise_floor():
    n, k, s = 40, 2, 0.1
    M = Flat(k=k, n=n)
    X = M.sample(2000, s, np.random.default_rng(6))
    Y = SMOTE(1).fit(X).sample(20000, np.random.default_rng(7))
    ratio = np.sqrt(np.mean(M.dist(Y) ** 2)) / (s * np.sqrt(2 * (n - k) / 3))
    assert 0.97 < ratio < 1.06


# 13: Proposition 6(ii): corrected residual identity (oracle orientation)
def test_prop6_identity():
    n, k, p, s = 30, 2, 8, 0.2
    Q = random_orthonormal(n, k)
    P_perp = np.eye(n) - Q @ Q.T
    rng = np.random.default_rng(8)
    vals = []
    for _ in range(4000):
        X = rng.uniform(-1, 1, (p, k)) @ Q.T + s * rng.standard_normal((p, n))
        vals.append(np.mean(np.sum(((X - X.mean(0)) @ P_perp) ** 2, 1)))
    assert abs(np.mean(vals) / (s ** 2 * (n - k) * (p - 1) / p) - 1) < 0.02


# 14: Marchenko-Pastur median at beta = 1 and Gavish-Donoho estimate on pure noise
def test_noise_estimate():
    assert abs(mp_median(1.0) - 0.6528) < 1e-3
    X = 0.3 * np.random.default_rng(9).standard_normal((400, 200))
    assert abs(gavish_donoho_sigma(X) / 0.3 - 1) < 0.05


# 15: MLE intrinsic dimension on a flat 2-plane
def test_mle_dimension():
    X = Flat(k=2, n=10).sample(1000, 0.0, np.random.default_rng(10))
    assert abs(mle_dimension(X) - 2) < 0.3


# 16: Proposition 7(i): leaves partition X, sizes >= n_min, depth bound
def test_prop7_partition_depth():
    X = SwissRoll().sample(500, 0.0, np.random.default_rng(11))
    g = APMA(k=2, tol=0.01).fit(X)
    idx = np.sort(np.concatenate([L["idx"] for L in g.leaves]))
    assert np.array_equal(idx, np.arange(len(X)))
    assert min(len(L["idx"]) for L in g.leaves) >= g.nmin
    assert g.depth < 1 + np.log2(len(X) / g.nmin)


# 17: Proposition 7(iii): tau -> 0 gives SMOTE-1 output distribution
def test_prop7_smote1_limit():
    X = Helix().sample(200, 0.0, np.random.default_rng(12))
    g = APMA(k=1, tol=-1.0).fit(X)                     # no leaf certified
    assert g.frac_certified == 0.0
    Y = g.sample(20000, np.random.default_rng(13))
    Z = SMOTE(1).fit(X).sample(20000, np.random.default_rng(14))
    M = Helix()
    e1, e2 = M.dist(Y[:3000]), M.dist(Z[:3000])
    assert abs(e1.mean() / e2.mean() - 1) < 0.1


# 18: Proposition 7(iii): tau >= rho_root gives one leaf and projection onto the global flat
def test_prop7_global_flat_limit():
    X = Torus(n=30).sample(300, 0.05, np.random.default_rng(15))
    rho, c, U, _ = flatness_indicator(X, 3, 0.0)
    g = APMA(k=3, sigma=0.0, tol=rho + 1e-9).fit(X)
    assert g.n_leaves == 1 and g.leaves[0]["certified"]
    Y = g.sample(200, np.random.default_rng(16))
    R = (Y - c) - ((Y - c) @ U) @ U.T
    assert np.max(np.linalg.norm(R, axis=1)) < 1e-9


def test_write_excel_results(tmp_path):
    from openpyxl import load_workbook

    (tmp_path / "e2_fidelity.csv").write_text("setting,N,err\nflat,25,0.125\n", encoding="utf-8")
    (tmp_path / "e6_classification.csv").write_text(
        "protocol,task,trial,auc\nA,digits-0,1,0.875\n", encoding="utf-8")
    output = tmp_path / "results.xlsx"
    write_excel_results(output, tmp_path)

    workbook = load_workbook(output, read_only=True, data_only=True)
    assert workbook.sheetnames == ["E2 fidelity", "E6 classification"]
    assert list(workbook["E2 fidelity"].values) == [
        ("setting", "N", "err"), ("flat", 25, 0.125)]
    assert list(workbook["E6 classification"].values) == [
        ("protocol", "task", "trial", "auc"), ("A", "digits-0", 1, 0.875)]
    workbook.close()


def run_tests(argv=None):
    if pytest is None:
        sys.exit("pytest is required for the `tests` command")
    return pytest.main(["-q", __file__, *(argv or [])])


# ==========================================================================
# command-line entry point
# ==========================================================================
COMMANDS = {
    "all": main_all,
    "fig1": main_fig1,
    "fig2_3": main_fig2_fig3,
    "fig5": main_fig5,
    "fig6": main_fig6,
    "fig7": main_fig7,
    "e2": main_e2,
    "e6": main_e6,
    "table5": main_table5,
    "tests": run_tests,
}
WITH_ARGS = ("all", "e2", "e6", "tests")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] not in COMMANDS:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd in WITH_ARGS:
        return COMMANDS[cmd](rest)
    if rest:
        print(f"{cmd}: unexpected arguments {rest}", file=sys.stderr)
        return 2
    return COMMANDS[cmd]()


if __name__ == "__main__":
    sys.exit(main())
