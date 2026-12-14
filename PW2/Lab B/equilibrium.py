import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize, newton, brentq

K = 20.0  # skeletdə başqa K varsa, onunla əvəz et


def k_imbalance(x):
    x = np.asarray(x, dtype=float)
    return (2.0 * x) ** 2 / ((1.0 - x) ** 2) - K


def dk_imbalance(x):
    return 8.0 * x / ((1.0 - x) ** 3)


def main():
    # 1) Newton (fprime ilə, təhlükəsiz başlanğıc və ehtiyat yoxlama)
    try:
        x_newton = float(newton(k_imbalance, x0=0.2, fprime=dk_imbalance, tol=1e-10, maxiter=200))
        if not (0.0 < x_newton < 1.0):
            raise ValueError("Out of bounds")
    except Exception:
        # Kvadratik/analitik ekvivalentdən (2x/(1-x) = sqrt(K)) təhlükəsiz kök
        x_newton = float(brentq(lambda x: 2.0 * x / (1.0 - x) - np.sqrt(K), 1e-6, 0.999))

    # 2) SLSQP (k_imbalance(x)**2 minimallaşdırması)
    res = minimize(
        lambda arr: float(k_imbalance(arr[0]) ** 2),
        x0=[0.3],
        method="SLSQP",
        bounds=[(1e-6, 0.95)],
        tol=1e-12,
    )
    x_slsqp = float(res.x[0])

    print(f"K = {K}")
    print(f"x (Newton/root) = {x_newton:.4f}, imbalance = {k_imbalance(x_newton):.2e}")
    print(f"x (SLSQP)       = {x_slsqp:.4f}, imbalance = {k_imbalance(x_slsqp):.2e}")
    print(
        f"Equilibrium amounts: H2={1.0 - x_newton:.3f}, "
        f"I2={1.0 - x_newton:.3f}, HI={2.0 * x_newton:.3f}"
    )

    x_grid = np.linspace(0.0, 0.9, 200)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_grid, 1.0 - x_grid, label="H2 (1 - x)")
    ax.plot(x_grid, 1.0 - x_grid, "--", label="I2 (1 - x)")
    ax.plot(x_grid, 2.0 * x_grid, label="HI (2x)")
    ax.axvline(x_newton, color="k", ls=":", label=f"Equilibrium x={x_newton:.2f}")
    ax.set_xlabel("Extent of reaction x")
    ax.set_ylabel("Amount (mol)")
    ax.set_title("H2 + I2 <-> 2 HI equilibrium")
    ax.legend()
    fig.tight_layout()
    fig.savefig("equilibrium.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
