"""
PW2 Lab A -- Motion from tracking data.

Read noisy free-fall position measurements, then:
- differentiate once  -> velocity
- differentiate twice -> acceleration (should be ~ constant -g, but noisy!)
- integrate the acceleration back up -> recover velocity and position

Complete the TODOs. Run:  python analysis.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid


def main():
    # TODO 1: read freefall.csv into arrays t and y
    data = np.loadtxt("freefall.csv", delimiter=",", skiprows=1)
    t = data[:, 0]
    y = data[:, 1]

    # TODO 2: compute velocity v and acceleration a
    v = np.gradient(y, t)
    a = np.gradient(v, t)

    mean_a = np.mean(a)
    std_a = np.std(a)
    print(f"Mean acceleration: {mean_a:.4f} m/s^2")
    print(f"Std acceleration:  {std_a:.4f} m/s^2")
    print(f"Difference from -9.81: {mean_a - (-9.81):.4f} m/s^2")

    # TODO 3: integrate a back up to recover velocity and position
    v_rec = cumulative_trapezoid(a, t, initial=0) + v[0]
    y_rec = cumulative_trapezoid(v_rec, t, initial=0) + y[0]

    max_diff = np.max(np.abs(y - y_rec))
    print(f"Max position difference: {max_diff:.4f} m")

    # TODO 4: make a figure with 3 stacked panels: position, velocity, acceleration
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)

    axes[0].plot(t, y, label="Measured y", linewidth=1.8)
    axes[0].plot(t, y_rec, "--", label="Recovered y", linewidth=1.5)
    axes[0].set_ylabel("Position y (m)")
    axes[0].set_title("Free-Fall Motion Analysis")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, v, label="Differentiated v", linewidth=1.8)
    axes[1].plot(t, v_rec, "--", label="Recovered v", linewidth=1.5)
    axes[1].set_ylabel("Velocity v (m/s)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, a, label="Differentiated a", linewidth=1.5)
    axes[2].axhline(-9.81, color="red", linestyle="--", label="True -9.81 m/s²")
    axes[2].set_xlabel("Time t (s)")
    axes[2].set_ylabel("Acceleration a (m/s²)")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("motion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
