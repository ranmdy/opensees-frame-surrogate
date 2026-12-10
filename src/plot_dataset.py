"""Overview plots of the batch: all pushover curves, and a few output histograms."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

df = pd.read_csv(ROOT / 'data' / 'results.csv')
curves = np.load(ROOT / 'data' / 'pushover_curves.npz')

colours = {'reached_target': '0.65', 'strength_drop': 'tab:red', 'nonconverged': 'tab:blue'}
fig, ax = plt.subplots(figsize=(7, 4.2))
# draw the common case first so the odd ones sit on top
for status in ['reached_target', 'strength_drop', 'nonconverged']:
    for _, row in df[df.status == status].iterrows():
        c = curves[f'run{int(row.run_id):03d}']
        ls = ':' if not row.use_for_surrogate else '-'
        ax.plot(100 * c[:, 0], c[:, 1] / row.total_weight_kN, color=colours[status],
                lw=0.7 if status == 'reached_target' else 1.1, ls=ls)
for status, col in colours.items():
    n = (df.status == status).sum()
    ax.plot([], [], color=col, label=f'{status.replace("_", " ")} ({n})')
ax.plot([], [], color='k', ls=':', label='beams yield under gravity (2)')
ax.set_xlabel('roof drift (%)')
ax.set_ylabel('base shear / seismic weight')
ax.set_xlim(0, 5.6)
ax.set_ylim(0, None)
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / 'figures' / 'all_pushover_curves.png', dpi=150)
plt.close(fig)

cols = [('T1_s', 'T1 (s)'), ('vmax_over_W', 'Vmax / W'),
        ('drift_yield', 'roof drift at yield'), ('max_idr_at_2pct', 'max IDR at 2% roof drift')]
use = df[df.use_for_surrogate]
fig, axes = plt.subplots(1, 4, figsize=(12, 2.8))
for ax, (col, label) in zip(axes, cols):
    ax.hist(use[col].dropna(), bins=25, color='0.4')
    ax.set_xlabel(label)
axes[0].set_ylabel('runs')
fig.tight_layout()
fig.savefig(ROOT / 'figures' / 'output_histograms.png', dpi=150)
plt.close(fig)
