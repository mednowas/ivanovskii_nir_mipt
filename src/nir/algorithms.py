"""Проксимальные градиентные методы и учёт вычислений функции и градиента."""

import numpy as np

E = np.e
NU = 0.567143290409784
M_FLOOR = 1e-10
A_CAP = 10000000000.0


class History:
    """Значения F, стоимость итераций и число нарушений монотонности."""

    def __init__(self, problem, x0):
        self.F = [problem.F(x0)]
        self.calls = [0]
        self.n = 0
        self.problem = problem
        self.viol = 0

    def rec(self, x, ncalls):
        self.n += ncalls
        Fx = self.problem.F(x)
        if Fx > self.F[-1] + 1e-12 * max(1.0, abs(self.F[-1])):
            self.viol += 1
        self.F.append(Fx)
        self.calls.append(self.n)


def proximal_gradient(problem, n, theta=0.7, M0=1.0):
    """Проксимальный шаг с квадратичной моделью и удвоением её кривизны."""
    x = problem.x0.copy()
    lg = History(problem, x)
    M = M0
    fx = problem.f(x)
    extra = 1
    for k in range(n):
        gr = problem.grad(x)
        c = 1 + extra
        extra = 0
        if k > 0:
            M = max(M * theta, M_FLOOR)
        while True:
            y = problem.prox(x - gr / M, 1 / M)
            d = y - x
            fy = problem.f(y)
            c += 1
            if np.isfinite(fy) and fy <= fx + gr @ d + 0.5 * M * (d @ d) + 1e-12 * abs(fx):
                break
            M *= 2
            if M > 1e300:
                raise RuntimeError("Backtracking failed to find a finite step")
        x, fx = (y, fy)
        lg.rec(x, c)
    return lg


def clipped_step(problem, x, gr, kind):
    """Безопасный шаг A или шаг G с коэффициентом ν = exp(−ν)."""
    if kind == "A" and hasattr(problem, "safe_step"):
        return problem.safe_step(x, gr)
    s = problem.clip_s(x, gr)
    if kind == "A":
        return 1.0 / (E * problem.c0 + (E + 1) * problem.c1 * s + problem.c1 * problem.Gh)
    return NU / (problem.c0 + problem.c1 * s)


def clipped_gradient(problem, n, kind):
    x = problem.x0.copy()
    lg = History(problem, x)
    etas = []
    for _ in range(n):
        gr = problem.grad(x)
        eta = clipped_step(problem, x, gr, kind)
        etas.append(eta)
        x = problem.prox(x - eta * gr, eta)
        lg.rec(x, 1)
    lg.etas = np.array(etas)
    return lg


def adaptive_clipping(problem, n, theta=0.7, M0=1.0):
    """Подбор масштаба M при фиксированном отношении L₁/L₀."""
    r = problem.c1 / problem.c0
    x = problem.x0.copy()
    lg = History(problem, x)
    M = M0
    fx = problem.f(x)
    extra = 1
    for k in range(n):
        gr = problem.grad(x)
        c = 1 + extra
        extra = 0
        s = problem.clip_s(x, gr)
        if k > 0:
            M = max(M * theta, M_FLOOR)
        while True:
            eta = 1.0 / (M * (1 + r * s))
            y = problem.prox(x - eta * gr, eta)
            d = y - x
            fy = problem.f(y)
            c += 1
            if np.isfinite(fy) and fy <= fx + gr @ d + d @ d / (2 * eta) + 1e-12 * abs(fx):
                break
            M *= 2
            if M > 1e300:
                raise RuntimeError("Backtracking failed to find a finite step")
        x, fx = (y, fy)
        lg.rec(x, c)
    return lg


def prox_adgd(problem, n):
    """prox-AdGD с локальной оценкой кривизны и параметром c = 2."""
    x_prev = problem.x0.copy()
    lg = History(problem, x_prev)
    g_prev = problem.grad(x_prev)
    a_prev = 0.001 / (1.0 + np.linalg.norm(g_prev))
    theta = 1.0 / 3.0
    x = problem.prox(x_prev - a_prev * g_prev, a_prev)
    lg.rec(x, 1)
    for _ in range(n - 1):
        gr = problem.grad(x)
        dx = np.linalg.norm(x - x_prev)
        dg = np.linalg.norm(gr - g_prev)
        Lk = dg / dx if dx > 0 else 0.0
        t1 = np.sqrt(2.0 / 3.0 + theta) * a_prev
        q = 2 * a_prev**2 * Lk**2 - 1
        t2 = a_prev / np.sqrt(q) if q > 0 else np.inf
        a = min(t1, t2, A_CAP)
        x_new = problem.prox(x - a * gr, a)
        theta = a / a_prev
        x_prev, g_prev, a_prev, x = (x, gr, a, x_new)
        lg.rec(x, 1)
    return lg


def fista(problem, n, decrease=0.9, M0=1.0):
    """FISTA с бэктрекингом и проекцией экстраполированной точки."""
    x = problem.x0.copy()
    y = x.copy()
    t = 1.0
    M = M0
    lg = History(problem, x)
    for _ in range(n):
        M = max(M * decrease, M_FLOOR)
        c = 0
        fy = problem.f(y)
        c += 1
        if not np.isfinite(fy):
            y = x.copy()
            fy = problem.f(y)
            c += 1
        gr = problem.grad(y)
        c += 1
        while True:
            v = problem.prox(y - gr / M, 1 / M)
            d = v - y
            fv = problem.f(v)
            c += 1
            if np.isfinite(fv) and fv <= fy + gr @ d + 0.5 * M * (d @ d) + 1e-12 * abs(fy):
                break
            M *= 2
            if M > 1e300:
                raise RuntimeError("Backtracking failed to find a finite step")
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        y = problem.project_y(v + (t - 1) / t_new * (v - x))
        x, t = (v, t_new)
        lg.rec(x, c)
    lg.x_final = x
    return lg


def constant_step(problem, n):
    x = problem.x0.copy()
    lg = History(problem, x)
    for _ in range(n):
        gr = problem.grad(x)
        x = problem.prox(x - gr / problem.L, 1 / problem.L)
        lg.rec(x, 1)
    return lg


def similar_triangles(problem, n, variant, M0=1.0, diag=False):
    """Метод подобных треугольников: variant равен reset или adapt."""
    x = problem.x0.copy()
    v = x.copy()
    A = 0.0
    Mprev = M0
    lg = History(problem, x)
    D = []
    for k in range(1, n + 1):
        M = M0 if variant == "reset" or k == 1 else max(Mprev / 2, 1e-12)
        c = 0
        doubled = False
        while True:
            a = (1 + np.sqrt(1 + 8 * M * A)) / (4 * M)
            An = A + a
            y = (A * x + a * v) / An
            gy = problem.grad(y)
            fy = problem.f(y)
            vn = problem.prox(v - a * gy, a)
            xn = (A * x + a * vn) / An
            fx = problem.f(xn)
            c += 3
            d = xn - y
            if (
                np.isfinite(fx)
                and np.isfinite(fy)
                and (fx <= fy + gy @ d + 0.5 * M * (d @ d) + 1e-12 * abs(fy))
            ):
                break
            M *= 2
            doubled = True
            if M > 1e300:
                raise RuntimeError("Backtracking failed to find a finite step")
        if diag:
            D.append((doubled, a / An, float(np.linalg.norm(d)), M, y.copy()))
        x, v, A, Mprev = (xn, vn, An, M)
        lg.rec(x, c)
    lg.x_final = x
    lg.diag = D
    return lg


def prox_adgd_inexact(problem, n, c, delta, rule, amax, rng):
    """Оракул ∇f + δξ; rule: exact, naive или thresh; ‖ξ‖ = 1."""

    def oracle(x):
        g = problem.grad(x)
        if rule == "exact" or delta == 0:
            return (g, g)
        xi = rng.standard_normal(x.size)
        xi /= np.linalg.norm(xi)
        return (g + delta * xi, g)

    x_prev = problem.x0.copy()
    lg = History(problem, x_prev)
    gt_prev, g_prev = oracle(x_prev)
    a_prev = min(amax, 0.001 / (1.0 + np.linalg.norm(gt_prev)))
    theta = 1.0 / 3.0
    x = problem.prox(x_prev - a_prev * gt_prev, a_prev)
    lg.rec(x, 1)
    alphas = [a_prev]
    viol_hat = 0
    for _ in range(n - 1):
        gt, g = oracle(x)
        dx = np.linalg.norm(x - x_prev)
        if dx > 0:
            dgt = np.linalg.norm(gt - gt_prev)
            Lh = (max(dgt - 2 * delta, 0.0) if rule == "thresh" else dgt) / dx
            Lex = np.linalg.norm(g - g_prev) / dx
            if rule == "thresh" and Lh > Lex * (1 + 1e-09) + 1e-12:
                viol_hat += 1
        else:
            Lh = 0.0
        t1 = np.sqrt(2.0 / 3.0 + theta) * a_prev
        q = c * a_prev**2 * Lh**2 - 1
        t2 = a_prev / np.sqrt(q) if q > 0 else np.inf
        a = min(amax, t1, t2, A_CAP)
        x_new = problem.prox(x - a * gt, a)
        theta = a / a_prev
        x_prev, gt_prev, g_prev, a_prev, x = (x, gt, g, a, x_new)
        alphas.append(a)
        lg.rec(x, 1)
    lg.alphas = np.array(alphas)
    lg.viol_hat = viol_hat
    lg.x_final = x
    return lg
