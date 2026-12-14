import numpy as np
from scipy.optimize import minimize, newton


def grad_descent(grad_f, x0, lr=0.05, steps=800):
    x = float(x0)
    for _ in range(steps):
        g = grad_f(x)
        if not np.isfinite(g):
            break
        x = x - lr * g
        if abs(x) > 1e6:
            break
    return x


def run_suite(name, fn, d1, d2, starts, lr):
    print(f"=== {name} ===")
    for x0 in starts:
        gd = grad_descent(d1, x0, lr=lr, steps=800)
        try:
            nw = newton(d1, x0=x0, fprime=d2, maxiter=100)
            nw_curv = d2(nw)
            nw_kind = "min" if nw_curv > 0 else ("max" if nw_curv < 0 else "saddle")
        except Exception as e:
            nw, nw_curv, nw_kind = np.nan, np.nan, f"err({e})"

        sq = lambda x: fn(x[0])
        dsq = lambda x: np.array([d1(x[0])])
        res = minimize(sq, x0=[float(x0)], jac=dsq, method="SLSQP")
        slsqp_x = float(res.x[0])

        print(
            f"x0={x0}: GD={gd:.4f}, Newton={nw:.4f} (g''={nw_curv:.3f}, {nw_kind}), "
            f"SLSQP={slsqp_x:.4f}"
        )


def main():
    f = lambda x: (x - 3.0) ** 2 + 1.0
    df = lambda x: 2.0 * (x - 3.0)
    d2f = lambda x: 2.0
    run_suite("2A: f(x) = (x-3)^2 + 1", f, df, d2f, [0.0], lr=0.1)

    g = lambda x: x**4 - 3.0 * x**2 + x + 5.0
    dg = lambda x: 4.0 * x**3 - 6.0 * x + 1.0
    d2g = lambda x: 12.0 * x**2 - 6.0
    run_suite("2B: g(x) = x^4 - 3x^2 + x + 5", g, dg, d2g, [0.0, 2.0], lr=0.01)


if __name__ == "__main__":
    main()
