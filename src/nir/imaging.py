"""Периодическая свёртка, полная вариация и приближённый проксимальный оператор."""

import numpy as np
from skimage import color, data, transform


def load_camera(n=256):
    u = data.camera().astype(float) / 255.0
    return transform.resize(u, (n, n), anti_aliasing=True)


def load_hubble(n=256, r0=0, c0=0):
    u = color.rgb2gray(data.hubble_deep_field()).astype(float)
    u = u[r0 : r0 + n, c0 : c0 + n]
    u = u - u.min()
    return u / u.max()


def gaussian_psf_fft(n, sigma):
    """Передаточная функция нормированного гауссова ядра периодической свёртки."""
    x = np.fft.fftfreq(n) * n
    X, Y = np.meshgrid(x, x, indexing="ij")
    k = np.exp(-(X**2 + Y**2) / (2 * sigma**2))
    k /= k.sum()
    return np.fft.fft2(k)


class Blur:
    """Оператор размытия A и сопряжённый оператор At на квадратном изображении."""

    def __init__(self, n, sigma):
        self.H = gaussian_psf_fft(n, sigma)
        self.norm = np.abs(self.H).max()

    def A(self, u):
        return np.real(np.fft.ifft2(self.H * np.fft.fft2(u)))

    def At(self, v):
        return np.real(np.fft.ifft2(np.conj(self.H) * np.fft.fft2(v)))


def psnr(u, ref):
    mse = np.mean((u - ref) ** 2)
    return 10 * np.log10(ref.max() ** 2 / mse)


def grad2(u):
    gx = np.roll(u, -1, 0) - u
    gy = np.roll(u, -1, 1) - u
    return (gx, gy)


def div2(px, py):
    return px - np.roll(px, 1, 0) + (py - np.roll(py, 1, 1))


def tv(u):
    gx, gy = grad2(u)
    return np.sum(np.sqrt(gx**2 + gy**2))


def prox_tv(z, tau, n_inner, p0=None):
    """FGP для minᵤ ‖u − z‖²/2 + τ TV(u); возвращает u и двойственную переменную."""
    if p0 is None:
        px = np.zeros_like(z)
        py = np.zeros_like(z)
    else:
        px, py = p0
    qx, qy = (px.copy(), py.copy())
    t = 1.0
    for _ in range(n_inner):
        u = z + tau * div2(qx, qy)
        gx, gy = grad2(u)
        rx = qx - gx / (8 * tau) * -1
        ry = qy - gy / (8 * tau) * -1
        nrm = np.maximum(1.0, np.sqrt(rx**2 + ry**2))
        px_new, py_new = (rx / nrm, ry / nrm)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        qx = px_new + (t - 1) / t_new * (px_new - px)
        qy = py_new + (t - 1) / t_new * (py_new - py)
        px, py, t = (px_new, py_new, t_new)
    u = z + tau * div2(px, py)
    return (u, (px, py))


def prox_tv_nonneg(z, tau, n_inner, p0=None):
    """FGP для TV-prox с ограничением u ≥ 0 и тёплым стартом p0."""
    if p0 is None:
        px = np.zeros_like(z)
        py = np.zeros_like(z)
    else:
        px, py = p0
    qx, qy = (px.copy(), py.copy())
    t = 1.0
    for _ in range(n_inner):
        u = np.maximum(z + tau * div2(qx, qy), 0.0)
        gx, gy = grad2(u)
        rx = qx + gx / (8 * tau)
        ry = qy + gy / (8 * tau)
        nrm = np.maximum(1.0, np.sqrt(rx**2 + ry**2))
        px_new, py_new = (rx / nrm, ry / nrm)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        qx = px_new + (t - 1) / t_new * (px_new - px)
        qy = py_new + (t - 1) / t_new * (py_new - py)
        px, py, t = (px_new, py_new, t_new)
    u = np.maximum(z + tau * div2(px, py), 0.0)
    return (u, (px, py))


class PoissonKL:
    """Член данных Σᵢ[(Au + β)ᵢ − bᵢ log(Au + β)ᵢ]."""

    def __init__(self, blur, b, beta):
        self.B, self.b, self.beta = (blur, b, beta)

    def t(self, u):
        return self.B.A(u) + self.beta

    def f(self, u):
        t = self.t(u)
        if np.any(t <= 0):
            return np.inf
        return np.sum(t - self.b * np.log(t))

    def grad(self, u):
        t = self.t(u)
        return self.B.At(1.0 - self.b / t)

    def hess_vec(self, u, v):
        t = self.t(u)
        return self.B.At(self.b / t**2 * self.B.A(v))

    def lam_max(self, u, iters=30, seed=0):
        rng = np.random.default_rng(seed)
        v = rng.standard_normal(u.shape)
        v /= np.linalg.norm(v)
        lam = 0.0
        for _ in range(iters):
            w = self.hess_vec(u, v)
            lam = np.linalg.norm(w)
            v = w / lam
        return lam

    def global_L(self):
        return self.B.norm**2 * self.b.max() / self.beta**2
