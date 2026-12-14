# PW5: Signal Processing — Earthquake Location and Magnitude

## Summary Table

| Event | tP (s) | tS (s) | t_peak (s) | R (km) | PGV (cm/s) | M |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| seismogram_A | 108.42 | 144.08 | 152.03 | 306.1 | 1.5105 | 6.66 |
| seismogram_B | 84.25 | 102.43 | 104.96 | 156.1 | 0.5711 | 5.36 |

- **Closest earthquake:** `seismogram_B` (156.1 km)
- **Strongest earthquake:** `seismogram_A` (M 6.66)

## Figures & Answers to "Why" Questions

### 1. Look at the record
![Raw channels](figs/step1_channels.png)
![First 60 s zoom](figs/step1_zoom60.png)

The first, weaker shaking (P-wave) is clearest on **Z**, while the stronger shaking (S-wave) is largest on the horizontal channels (**N**, **E**). In the first 60 s, the station is not completely still—background noise is present.

### 2. Spectrum (FFT)
![FFT index and frequency](figs/step2a_fft.png)
![Log-log spectrum](figs/step2b_loglog.png)

`fftfreq` maps array indices to physical frequencies (Hz). For a real-valued signal, the FFT is symmetric (mirrored) around 0 Hz. The quiet 60 s spectrum highlights the microseism background noise, whereas the earthquake adds energy mainly in the mid/passband frequencies.

### 3. Inverse FFT & Band-pass Filter
![Removed signal](figs/step3c_removed.png)

`np.fft.ifft(np.fft.fft(Z)).real` matches `Z` (`allclose` is True), confirming the transform is reversible so frequency-domain masking yields a valid time-domain signal. The `0.5–10 Hz` cut-offs keep the main seismic band while removing low-frequency drift/microseism and high-frequency noise.

### 4. Envelope Windows
![Envelopes](figs/step4_envelopes.png)

A `0.05 s` window is too noisy/jagged; a `5 s` window over-smooths and delays the onset. `0.5 s` balances clarity and timing.

### 5. Arrival Times
![Arrivals](figs/step5_arrivals.png)

For `seismogram_A`, `t_peak` (152.03 s) arrives ~8 s after `tS` (144.08 s). Using the peak as an arrival time inflates `tS - tP` and overestimates distance `R`.

### 6. Distance & Origin Time
For `seismogram_A` ($v_P = 6.2$ km/s, $v_S = 3.6$ km/s): $R = 306.1$ km, $t_0 \approx 59.04$ s. A $\pm 1$ s uncertainty in $t_S$ changes $R$ by $\approx \pm 8.6$ km.

### 7. Spectrogram
![Spectrogram](figs/step7_spectrogram.png)

Unlike the single spectrum in step 2, the spectrogram shows **when** each frequency arrives (P, S, and later slower surface waves).

### 8. Magnitude & PGV
$\text{PGV}_A = 1.5105$ cm/s ($M = 6.66$), $\text{PGV}_B = 0.5711$ cm/s ($M = 5.36$). Including $\log_{10} R$ corrects for geometric spreading so distant events are not under-rated. For a +1 magnitude unit at the same distance, PGV increases by $10^{0.55} \approx 3.55\times$.

### 10. Snakemake Tests
- **(a)** Deleting `results/` and running `snakemake --cores 1` runs `analyse`, `report`, and `all`.
- **(b)** Re-running with no changes reports nothing to do because outputs are up to date.
- **(c)** Editing only `report.py` text reruns only `report` (and `all`).
- **(d)** Editing cutoff `b` in `analyse.py` reruns `analyse` and `report` because `events.csv` changes.
