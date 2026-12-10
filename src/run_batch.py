"""Latin hypercube batch: 200 frames, modal + pushover on each.

python src/run_batch.py            # 200 runs, 4 processes
python src/run_batch.py --n 10     # quick test

Writes data/samples.csv (inputs only), data/results.csv (one row per run,
failed runs included) and data/pushover_curves.npz.
"""
import argparse
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).parent))

ROOT = Path(__file__).resolve().parents[1]

# name: (low, high). Reasons are in notes/parameter_ranges.md
RANGES = {
    'storey_height': (3.0, 4.2),   # m
    'bay_width':     (4.5, 8.0),   # m
    'col_depth':     (0.40, 0.70), # m, square columns
    'beam_depth':    (0.45, 0.75), # m, beam width fixed at 0.30
    'fc':            (25.0, 45.0), # MPa
    'fy':            (400.0, 520.0),  # MPa
    'col_rho':       (0.010, 0.035),
    'floor_load':    (20.0, 50.0), # kN/m on each beam, seismic weight
}

SEED = 20261209


def make_samples(n):
    sampler = qmc.LatinHypercube(d=len(RANGES), seed=SEED)
    unit = sampler.random(n)
    lo = np.array([r[0] for r in RANGES.values()])
    hi = np.array([r[1] for r in RANGES.values()])
    df = pd.DataFrame(qmc.scale(unit, lo, hi), columns=list(RANGES))
    df.insert(0, 'run_id', np.arange(n))
    return df


def one_run(row):
    import frame  # imported in the worker so each process has its own OpenSees domain

    p = {k: float(row[k]) for k in RANGES}
    out = {'run_id': int(row['run_id']), **p}
    out['beam_gravity_dcr'] = frame.beam_gravity_dcr(p)
    curve = None
    t0 = time.time()
    try:
        info = frame.build_frame(p)
        out['total_weight_kN'] = info['total_weight']
        if not frame.run_gravity(p, info):
            out['status'] = 'gravity_failed'
            return out, curve
        periods = frame.run_modal(3)
        out['T1_s'], out['T2_s'], out['T3_s'] = periods
        curve = frame.run_pushover(p, info)
        out['status'] = curve['status']
        out['n_fallback_steps'] = curve['n_fallback_steps']
        out.update(frame.summarise_pushover(curve, info['total_weight']))
        # if the run died while the curve was still climbing, Vmax is only a lower bound
        rd, v = curve['roof_drift'], curve['base_shear']
        k = np.searchsorted(rd, rd[-1] - 0.0025)
        out['vmax_lower_bound'] = bool(curve['status'] == 'nonconverged'
                                       and v[-1] >= 0.995 * v.max() and v[-1] >= v[k])
    except Exception as exc:
        out['status'] = 'exception'
        out['error'] = f'{type(exc).__name__}: {exc}'
        out['traceback'] = traceback.format_exc(limit=3)
    finally:
        out['runtime_s'] = round(time.time() - t0, 2)
    return out, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    samples = make_samples(args.n)
    (ROOT / 'data').mkdir(exist_ok=True)
    samples.to_csv(ROOT / 'data' / 'samples.csv', index=False)

    rows, curves = [], {}
    rows_in = [r for _, r in samples.iterrows()]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for out, curve in pool.map(one_run, rows_in):
            rows.append(out)
            if curve is not None:
                rid = out['run_id']
                curves[f'run{rid:03d}'] = np.column_stack(
                    [curve['roof_drift'], curve['base_shear'], curve['storey_drift']])
            print(f"run {out['run_id']:3d}  {out['status']:15s}  "
                  f"T1={out.get('T1_s', np.nan):.3f}  Vmax/W={out.get('vmax_over_W', np.nan):.3f}  "
                  f"{out['runtime_s']:.1f}s", flush=True)

    df = pd.DataFrame(rows).sort_values('run_id')
    df['use_for_surrogate'] = (df['beam_gravity_dcr'] < 1.0) & df['vmax_kN'].notna()
    tb = df.pop('traceback') if 'traceback' in df else None
    df.to_csv(ROOT / 'data' / 'results.csv', index=False)
    np.savez_compressed(ROOT / 'data' / 'pushover_curves.npz', **curves)

    print()
    print(df['status'].value_counts().to_string())
    if tb is not None and tb.notna().any():
        print('\nexceptions:')
        for rid, t in zip(df['run_id'], tb):
            if isinstance(t, str):
                print(f'run {rid}:\n{t}')


if __name__ == '__main__':
    main()
