from pathlib import Path
import pandas as pd

def main():
    df = pd.read_csv('results/events.csv')
    closest = df.loc[df['R_km'].idxmin(), 'event']
    strongest = df.loc[df['M'].idxmax(), 'event']
    lines = [f'Closest event: {closest}', f'Strongest earthquake: {strongest}', '']
    for _, r in df.iterrows():
        lines.append(
            f"{r['event']}: tP={r['t_p_s']:.2f} s, tS={r['t_s_s']:.2f} s, "
            f"R={r['R_km']:.1f} km, PGV={r['PGV_cm_s']:.4f} cm/s, M={r['M']:.2f}"
        )
    Path('results/report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
