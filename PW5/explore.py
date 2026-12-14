from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram

VP, VS = 6.2, 3.6

def bandpass(x, fs, a=0.5, b=10.0):
    N = len(x)
    X = np.fft.fft(x)
    f = np.fft.fftfreq(N, d=1.0 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0.0
    return np.fft.ifft(X).real

def envelope(x, fs, win_s=0.5):
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")

def main():
    figs = Path("figs")
    figs.mkdir(exist_ok=True)

    d = pd.read_csv("data/seismogram_A.csv")
    t = d["time_s"].to_numpy()
    Z, N_ch, E_ch = d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()
    fs = 1.0 / (t[1] - t[0])
    N_samp = len(Z)

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
    for ax, ch, lbl in zip(axes, [Z, N_ch, E_ch], ["Z", "N", "E"]):
        ax.plot(t, ch * 1000.0, lw=0.6)
        ax.set_ylabel(f"{lbl} (mm/s)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Step 1: Raw channels (seismogram_A)")
    fig.tight_layout()
    fig.savefig(figs / "step1_channels.png", dpi=150)
    plt.close(fig)

    mask_60 = t <= 60.0
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
    for ax, ch, lbl in zip(axes, [Z, N_ch, E_ch], ["Z", "N", "E"]):
        ax.plot(t[mask_60], ch[mask_60] * 1000.0, lw=0.6)
        ax.set_ylabel(f"{lbl} (mm/s)")
    axes[-1].set_xlabel("Time (s)")
    fig.suptitle("Step 1b: First 60 s zoom")
    fig.tight_layout()
    fig.savefig(figs / "step1_zoom60.png", dpi=150)
    plt.close(fig)

    X = np.fft.fft(Z)
    f = np.fft.fftfreq(N_samp, d=1.0 / fs)
    amp = np.abs(X) / N_samp * 2.0

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))
    ax1.plot(amp, lw=0.6)
    ax1.set_title("FFT amplitude vs index")
    ax2.plot(f, amp, lw=0.6)
    ax2.set_title("FFT amplitude vs frequency (Hz)")
    ax2.set_xlabel("Frequency (Hz)")
    fig.tight_layout()
    fig.savefig(figs / "step2a_fft.png", dpi=150)
    plt.close(fig)

    pos = f > 0
    X_q = np.fft.fft(Z[mask_60])
    f_q = np.fft.fftfreq(mask_60.sum(), d=1.0 / fs)
    pos_q = f_q > 0
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.loglog(f_q[pos_q], np.abs(X_q[pos_q]) / mask_60.sum() * 2.0, label="Quiet (first 60 s)", alpha=0.8)
    ax.loglog(f[pos], amp[pos], label="Whole record", alpha=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.legend()
    ax.set_title("Step 2b: Spectrum comparison")
    fig.tight_layout()
    fig.savefig(figs / "step2b_loglog.png", dpi=150)
    plt.close(fig)

    print("IFFT allclose:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
    Z_f = bandpass(Z, fs, 0.5, 10.0)
    N_f = bandpass(N_ch, fs, 0.5, 10.0)
    E_f = bandpass(E_ch, fs, 0.5, 10.0)
    removed = Z - Z_f

    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.plot(t, removed * 1000.0, lw=0.6)
    ax.set_title("Step 3c: Removed from Z (Z - Z_clean)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mm/s")
    fig.tight_layout()
    fig.savefig(figs / "step3c_removed.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    for w_s in [0.05, 0.5, 5.0]:
        ax.plot(t, envelope(Z_f, fs, w_s) * 1000.0, label=f"win={w_s} s", lw=0.9)
    ax.set_title("Step 4: Z envelopes")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mm/s")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figs / "step4_envelopes.png", dpi=150)
    plt.close(fig)

    env_z = envelope(Z_f, fs, 0.5)
    env_h = envelope(np.sqrt(N_f**2 + E_f**2), fs, 0.5)
    t_p = t[np.argmax(env_z > 0.05 * env_z.max())]
    t_s = t[np.argmax((t >= t_p + 2.0) & (env_h > 0.10 * env_h.max()))]
    R_km = (t_s - t_p) / (1.0 / VS - 1.0 / VP)
    t0 = t_p - R_km / VP
    dR = 1.0 / (1.0 / VS - 1.0 / VP)

    peaks, _ = find_peaks(env_h)
    t_peak = t[peaks[np.argmax(env_h[peaks])]] if len(peaks) else t[np.argmax(env_h)]
    print(f"tP={t_p:.2f}s, tS={t_s:.2f}s, t_peak={t_peak:.2f}s, R={R_km:.1f} km (+/- {dR:.1f} km), t0={t0:.2f}s")

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
    for ax, ch, lbl in zip(axes, [Z_f, N_f, E_f], ["Z_f", "N_f", "E_f"]):
        ax.plot(t, ch * 1000.0, lw=0.6)
        ax.axvline(t_p, color="r", ls="--", label="tP")
        ax.axvline(t_s, color="g", ls="--", label="tS")
        ax.set_ylabel(f"{lbl} (mm/s)")
    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(figs / "step5_arrivals.png", dpi=150)
    plt.close(fig)

    f_sp, ts_sp, S = spectrogram(Z, fs=fs, nperseg=256)
    f_mask = f_sp <= 10.0
    fig, ax = plt.subplots(figsize=(10, 4.5))
    pcm = ax.pcolormesh(ts_sp, f_sp[f_mask], 10 * np.log10(S[f_mask] + 1e-12), shading="auto")
    fig.colorbar(pcm, ax=ax, label="dB")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Step 7: Spectrogram of raw Z")
    fig.tight_layout()
    fig.savefig(figs / "step7_spectrogram.png", dpi=150)
    plt.close(fig)

    pgv = np.max(np.sqrt(N_ch**2 + E_ch**2)) * 100.0
    M = (np.log10(pgv) + np.log10(R_km) + 1.0) / 0.55
    print(f"PGV={pgv:.4f} cm/s, M={M:.2f}")

if __name__ == "__main__":
    main()
