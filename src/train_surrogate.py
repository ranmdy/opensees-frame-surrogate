"""Fit surrogate models to the batch results and compare them on a held-out split.

python src/train_surrogate.py

Models: a power-law fit (linear in log space) as the baseline, gradient boosting,
a small MLP and a Gaussian process. Every model predicts log(target), because all
the targets are positive and their errors scale with size.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / 'figures'
SEED = 0

FEATURES = ['storey_height', 'bay_width', 'col_depth', 'beam_depth',
            'fc', 'fy', 'col_rho', 'floor_load']
TARGETS = {
    'T1_s': 'T1 (s)',
    'vmax_over_W': 'Vmax / W',
    'drift_yield': 'roof drift at yield',
    'max_idr_at_2pct': 'max IDR at 2% roof drift',
}


def make_models():
    n = len(FEATURES)
    log_x = FunctionTransformer(np.log)
    gpr_kernel = (ConstantKernel(1.0, (1e-2, 1e2))
                  * Matern(length_scale=np.ones(n), length_scale_bounds=(1e-2, 1e3), nu=2.5)
                  + WhiteKernel(1e-3, (1e-8, 1e-1)))
    models = {
        'power law': make_pipeline(log_x, LinearRegression()),
        'gradient boosting': GradientBoostingRegressor(
            n_estimators=600, learning_rate=0.03, max_depth=3, subsample=0.8,
            random_state=SEED),
        'MLP': make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=(32, 32), activation='tanh', solver='lbfgs',
            alpha=1e-3, max_iter=5000, random_state=SEED)),
        'GP': make_pipeline(StandardScaler(), GaussianProcessRegressor(
            kernel=gpr_kernel, normalize_y=True, n_restarts_optimizer=5,
            random_state=SEED)),
    }
    return {name: TransformedTargetRegressor(m, func=np.log, inverse_func=np.exp)
            for name, m in models.items()}


def main():
    df = pd.read_csv(ROOT / 'data' / 'results.csv')
    df = df[df['use_for_surrogate']].copy()
    print(f'{len(df)} usable runs')

    train_idx, test_idx = train_test_split(df.index, test_size=0.2, random_state=SEED)
    rows = []
    predictions = {}
    importances = {}

    for target in TARGETS:
        sub = df.dropna(subset=[target])
        tr = sub.index.intersection(train_idx)
        te = sub.index.intersection(test_idx)
        X_tr, y_tr = sub.loc[tr, FEATURES].values, sub.loc[tr, target].values
        X_te, y_te = sub.loc[te, FEATURES].values, sub.loc[te, target].values

        for name, model in make_models().items():
            cv = cross_val_score(model, X_tr, y_tr, cv=KFold(5, shuffle=True, random_state=SEED),
                                 scoring='r2')
            model.fit(X_tr, y_tr)
            pred = model.predict(X_te)
            rows.append({
                'target': target, 'model': name,
                'n_train': len(tr), 'n_test': len(te),
                'cv_r2_mean': cv.mean(), 'cv_r2_std': cv.std(),
                'test_r2': r2_score(y_te, pred),
                'test_rmse': mean_squared_error(y_te, pred) ** 0.5,
                'test_mape_pct': 100 * mean_absolute_percentage_error(y_te, pred),
                'test_max_abs_pct': 100 * np.max(np.abs(pred - y_te) / y_te),
            })
            predictions[(target, name)] = (y_te, pred)
            if name in ('gradient boosting', 'GP'):
                imp = permutation_importance(model, X_te, y_te, n_repeats=30,
                                             random_state=SEED, scoring='r2')
                importances[(target, name)] = imp.importances_mean
            print(f'{target:16s} {name:18s} test R2 {rows[-1]["test_r2"]:.3f}  '
                  f'MAPE {rows[-1]["test_mape_pct"]:.1f}%  cv R2 {cv.mean():.3f}')

    metrics = pd.DataFrame(rows)
    metrics.to_csv(ROOT / 'data' / 'surrogate_metrics.csv', index=False, float_format='%.4f')

    imp_rows = []
    for (target, name), vals in importances.items():
        for f, v in zip(FEATURES, vals):
            imp_rows.append({'target': target, 'model': name, 'feature': f, 'importance': v})
    pd.DataFrame(imp_rows).to_csv(ROOT / 'data' / 'feature_importance.csv', index=False,
                                  float_format='%.4f')

    plot_parity(predictions, metrics)
    plot_importance(importances)


def plot_parity(predictions, metrics):
    model_names = list(make_models())
    fig, axes = plt.subplots(len(TARGETS), len(model_names), figsize=(12, 12))
    for i, (target, label) in enumerate(TARGETS.items()):
        for j, name in enumerate(model_names):
            ax = axes[i, j]
            y, p = predictions[(target, name)]
            lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
            pad = 0.05 * (hi - lo)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color='0.6', lw=0.8)
            ax.scatter(y, p, s=14, color='k', alpha=0.75)
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            m = metrics[(metrics.target == target) & (metrics.model == name)].iloc[0]
            ax.text(0.04, 0.96, f'R2 {m.test_r2:.3f}\nMAPE {m.test_mape_pct:.1f}%',
                    transform=ax.transAxes, va='top', fontsize=8)
            if i == 0:
                ax.set_title(name, fontsize=10)
            if j == 0:
                ax.set_ylabel(f'{label}\npredicted', fontsize=9)
            if i == len(TARGETS) - 1:
                ax.set_xlabel('OpenSees', fontsize=9)
            ax.tick_params(labelsize=7)
    fig.suptitle('Held-out runs, surrogate vs OpenSees', fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / 'parity_plots.png', dpi=150)
    plt.close(fig)


def plot_importance(importances):
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(14, 3.6), sharey=True)
    y = np.arange(len(FEATURES))
    for ax, (target, label) in zip(axes, TARGETS.items()):
        gb = importances[(target, 'gradient boosting')]
        gp = importances[(target, 'GP')]
        ax.barh(y - 0.2, gb, height=0.4, color='0.25', label='gradient boosting')
        ax.barh(y + 0.2, gp, height=0.4, color='0.7', label='GP')
        ax.set_title(label, fontsize=10)
        ax.set_xlabel('drop in test R2 when shuffled', fontsize=8)
        ax.tick_params(labelsize=8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(FEATURES)
    axes[0].invert_yaxis()
    axes[-1].legend(fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(FIG / 'feature_importance.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()
