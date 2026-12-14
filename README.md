# CSPC - Computer Science for Physics and Chemistry

My coursework repository. Each practical is under PW<n>/Lab <X>/.

## Setup

conda env create -f PW<n>/Lab\ <X>/environment.yml
conda activate cspc

---

## PW1 - Lab A: Reproducible Foundations

**What I built:**
- Created a reproducible Conda environment.
- Implemented and tested a radioactive decay simulation.
- Added tests for negative decay rates and the analytical decay law.
- Compared the performance of a pure-Python loop and NumPy.

**Speed comparison (loop vs NumPy):**
- loop : 3.7118 s
- numpy : 0.0004 s
- speed-up: 10132.09 x faster

**Tests:** all passing? (yes)

**Conclusion:**
- The NumPy version is much faster than the pure-Python loop.
- The tests confirm that the simulation starts with the correct number of atoms, rejects negative decay rates, and follows the analytical decay law on average.

## PW2 --- Lab A
- **Mean acceleration:** `-8.5797 m/s²` (difference from `-9.81 m/s²`: `1.2303 m/s²`)
- **Acceleration standard deviation:** `28.7161 m/s²` — acceleration is much noisier than position because applying numerical differentiation twice amplifies small measurement fluctuations between adjacent time steps.
- **Maximum recovered position error:** `0.7846 m` — integrating acceleration twice with `cumulative_trapezoid` suppresses random noise and accurately reconstructs the original trajectory (`PW2/Lab A/motion.png`).

## PW2 / Lab B — Optimization in Chemistry

- **Part 2 (`warmup.py`)**:
  - **2A** ($f(x) = (x-3)^2 + 1$, $x_0 = 0$): Gradient Descent, Newton və SLSQP hamısı $x \approx 3.0000$ nöqtəsində razılaşdı.
  - **2B** ($g(x) = x^4 - 3x^2 + x + 5$): Başlanğıc nöqtə və üsul nəticəyə təsir etdi. $x_0 = 0.0$ olduqda GD (`-1.3008`) və SLSQP (`-1.3009`) minimuma, Newton isə `0.1699` maksimumuna ($g'' = -5.653 < 0$) düşdü. $x_0 = 2.0$ olduqda GD və Newton `1.1309` minimumuna ($g'' = 9.347 > 0$), SLSQP isə `-1.3006` digər minimuma getdi.
- **Part 3 (`kinetics.py`)**: `kinetics.csv` Moodle-da/lokalda tapılmadığı üçün hələ icra edilməyib.
- **Part 4 (`equilibrium.py`)**: $K = 20.0$ üçün kök tapma və SLSQP $x \approx 0.6910$ qiymətində razılaşdı; tarazlıq miqdarları: $\text{H}_2 = 0.309\text{ mol}$, $\text{I}_2 = 0.309\text{ mol}$, $\text{HI} = 1.382\text{ mol}$ (`equilibrium.png` yaradıldı).
- **Part 5 (`titration.py`, bonus)**: `titration.csv` tapılmadığı üçün buraxılıb.
