from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

VP = 6.2  # km/s
VS = 3.6  # km/s


def bandpass(x, fs, a=0.5, b=10.0):
    N = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0.0
    return np.fft.ifft(X).real


def envelope(x, fs, win_s=0.5):
    w = max(1, int(round(win_s * fs)))
    kernel = np.ones(w) / w
    return np.convolve(np.abs(x), kernel, mode="same")


def analyse(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    z_raw = d["Z"].to_numpy()
    n_raw = d["N"].to_numpy()
    e_raw = d["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])

    z_f = bandpass(z_raw, fs, 0.5, 10.0)
    n_f = bandpass(n_raw, fs, 0.5, 10.0)
    e_f = bandpass(e_raw, fs, 0.5, 10.0)

    env_z = envelope(z_f, fs, 0.5)
    env_h = envelope(np.sqrt(n_f**2 + e_f**2), fs, 0.5)

    idx_p = int(np.argmax(env_z > 0.05 * env_z.max()))
    t_p = float(t[idx_p])

    mask_s = (t >= t_p + 2.0) & (env_h > 0.10 * env_h.max())
    idx_s = int(np.argmax(mask_s)) if np.any(mask_s) else idx_p
    t_s = float(t[idx_s])

    R_km = (t_s - t_p) / (1.0 / VS - 1.0 / VP)
    pgv_cm_s = float(np.max(np.sqrt(n_raw**2 + e_raw**2)) * 100.0)
    M = float((np.log10(pgv_cm_s) + np.log10(R_km) + 1.0) / 0.55)

    peaks, _ = find_peaks(env_h)
    t_peak = float(t[peaks[np.argmax(env_h[peaks])]]) if len(peaks) else float(t[np.argmax(env_h)])

    return {
        "event": Path(csv_file).stem,
        "t_p_s": t_p,
        "t_s_s": t_s,
        "t_peak_s": t_peak,
        "R_km": float(R_km),
        "PGV_cm_s": pgv_cm_s,
        "M": M,
    }


def main():
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        analyse("data/seismogram_A.csv"),
        analyse("data/seismogram_B.csv"),
    ]
    pd.DataFrame(rows).to_csv(out_dir / "events.csv", index=False)


if __name__ == "__main__":
    main()
