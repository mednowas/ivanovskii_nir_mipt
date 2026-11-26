"""Составные задачи F = f + g: квартика, cosh, KL-деконволюция и пуассоновская регрессия."""

import numpy as np


class Problem:
    """Интерфейс f, g, grad и prox для составной задачи F = f + g."""

    has_L = False

    def F(self, x):
        v = self.f(x)
        return v + self.g(x) if np.isfinite(v) else np.inf


class Quartic(Problem):
    """Квартичная функция ¼‖x − c‖⁴ с l1-регуляризацией, семейство P0."""

    def __init__(self, d, lam, R, rng):
        self.c = rng.standard_normal(d) / np.sqrt(d)
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        self.x0 = self.c + R * u
        self.lam, self.d = (lam, d)
        self.c0, self.c1 = (1.0, 2.0)
        self.Gh = lam * np.sqrt(d)
        self.f_inf = 0.0
        self.theory_valid = True

    def f(self, x):
        t = np.dot(x - self.c, x - self.c)
        return 0.25 * t * t

    def grad(self, x):
        y = x - self.c
        return np.dot(y, y) * y

    def g(self, x):
        return self.lam * np.abs(x).sum()

    def prox(self, z, eta):
        return np.sign(z) * np.maximum(np.abs(z) - eta * self.lam, 0.0)

    def clip_s(self, x, gr):
        return np.linalg.norm(gr)

    def project_y(self, y):
        return y


class Cosh(Problem):
    """Сумма cosh с заданным спектром матрицы A, семейство P1."""

    def __init__(self, d, kappa, lam, R, rng):
        U, _ = np.linalg.qr(rng.standard_normal((d, d)))
        V, _ = np.linalg.qr(rng.standard_normal((d, d)))
        s = np.logspace(0, -np.log10(kappa), d) if kappa > 1 else np.ones(d)
        self.A = U * s @ V.T
        Ainv = V / s @ U.T
        self.cvec = rng.standard_normal(d)
        w = R * rng.uniform(-1, 1, d)
        self.x0 = Ainv @ (self.cvec + w)
        self.lam, self.d = (lam, d)
        self.c0, self.c1 = (1.0, float(kappa))
        self.Gh = lam * np.sqrt(d)
        self.f_inf = float(d)
        self.theory_valid = True

    def f(self, x):
        z = self.A @ x - self.cvec
        with np.errstate(over="ignore"):
            v = np.cosh(z).sum()
        return v if np.isfinite(v) else np.inf

    def grad(self, x):
        z = self.A @ x - self.cvec
        with np.errstate(over="ignore"):
            return self.A.T @ np.sinh(z)

    def g(self, x):
        return self.lam * np.abs(x).sum()

    def prox(self, z, eta):
        return np.sign(z) * np.maximum(np.abs(z) - eta * self.lam, 0.0)

    def clip_s(self, x, gr):
        return np.linalg.norm(gr)

    def project_y(self, y):
        return y


class KLDeconvolution(Problem):
    """Одномерная пуассоновская деконволюция с фоном, семейство P2."""

    has_L = True

    def __init__(self, signal, blur_sigma, beta, lam, start, rng):
        n = signal.size
        x = np.fft.fftfreq(n) * n
        k = np.exp(-(x**2) / (2 * blur_sigma**2))
        k /= k.sum()
        self.H = np.fft.fft(k)
        self.b = rng.poisson(self.Aop(signal) + beta).astype(float)
        self.beta, self.lam, self.d = (beta, lam, n)
        bpos = self.b[self.b > 0]
        bplus = bpos.min() if bpos.size else 1.0
        self.c0, self.c1 = (4.0 / bplus, 2.0 / beta)
        self.Gh = lam * np.sqrt(n)
        self.L = self.b.max() / beta**2
        self.f_inf = None
        self.theory_valid = False
        self.x0 = np.zeros(n) if start == "zero" else np.full(n, max(self.b.mean() - beta, 0.001))
        self.signal = signal

    def Aop(self, u):
        return np.real(np.fft.ifft(self.H * np.fft.fft(u)))

    def ATop(self, v):
        return np.real(np.fft.ifft(np.conj(self.H) * np.fft.fft(v)))

    def f(self, x):
        t = self.Aop(x) + self.beta
        if np.any(t <= 0):
            return np.inf
        return float(np.sum(t - self.b * np.log(t)))

    def grad(self, x):
        t = self.Aop(x) + self.beta
        return self.ATop(1.0 - self.b / t)

    def g(self, x):
        return self.lam * x.sum() if np.all(x >= 0) else np.inf

    def prox(self, z, eta):
        return np.maximum(z - eta * self.lam, 0.0)

    def clip_s(self, x, gr):
        t = self.Aop(x) + self.beta
        return np.linalg.norm(1.0 - self.b / t)

    def project_y(self, y):
        return np.maximum(y, 0.0)


class PoissonRegression(Problem):
    """Пуассоновская регрессия с экспозицией e и l1-регуляризацией."""

    has_L = False
    theory_valid = False

    def __init__(self, X, y, expo, q, start, rng):
        self.X, self.y, self.e = (X, y, expo)
        self.n, self.d = X.shape
        self.rho = float(np.sqrt((X**2).sum(1)).max())
        self.a2 = (X**2).sum(1)
        g0 = X.T @ (expo - y) / self.n
        self.lam_max = float(np.abs(g0).max())
        self.lam = q * self.lam_max
        self.c0 = float((self.a2 * y).sum() / self.n)
        self.c1 = 1.0
        self.Gh = self.lam * np.sqrt(self.d)
        if start == "zero":
            self.x0 = np.zeros(self.d)
        else:
            xi = rng.standard_normal(self.d)
            self.x0 = xi * (6.0 / np.abs(X @ xi).max())
        self._cx = None
        self._cz = None

    def _z(self, x):
        if self._cx is None or not np.array_equal(x, self._cx):
            self._cx = x.copy()
            self._cz = self.X @ x
        return self._cz

    def f(self, x):
        z = self._z(x)
        with np.errstate(over="ignore"):
            v = float((self.e * np.exp(z) - self.y * z).sum() / self.n)
        return v if np.isfinite(v) else np.inf

    def _r(self, x):
        with np.errstate(over="ignore", invalid="ignore"):
            return self.e * np.exp(self._z(x)) - self.y

    def grad(self, x):
        return self.X.T @ self._r(x) / self.n

    def g(self, x):
        return self.lam * np.abs(x).sum()

    def prox(self, z, eta):
        return np.sign(z) * np.maximum(np.abs(z) - eta * self.lam, 0.0)

    def clip_s(self, x, gr):
        return float((self.a2 * np.abs(self._r(x))).sum() / self.n)

    def project_y(self, y):
        return y

    def safe_step(self, x, gr):
        K = self.c0 + self.clip_s(x, gr)
        gradient_bound = self.rho * (np.linalg.norm(gr) + self.Gh)
        curvature_step = 1.0 / (np.e * K) if K > 0 else np.inf
        gradient_step = 1.0 / gradient_bound if gradient_bound > 0 else np.inf
        return min(curvature_step, gradient_step)
