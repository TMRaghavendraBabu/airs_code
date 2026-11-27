"""Aggregation: mean +/- SD over seeds, Welch tests, Fig. 2 and Fig. 3 from results/*.pkl."""
import os, pickle, numpy as np
from scipy import stats
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'DejaVu Serif'; plt.rcParams['font.size'] = 8
R = 'results/'; os.makedirs('figs', exist_ok=True)
def L(n):
    try: return pickle.load(open(R + n + '.pkl', 'rb'))
    except Exception: return None
base, main, abl, wts, scl = L('baselines'), L('main'), L('ablation'), L('weights'), L('scaling')
FINAL = 2000
def per_seed(m, metric, ck=FINAL, noise='none'):
    if m in base: return base[m][noise][metric]
    if noise != 'none': return main[m]['noise'][noise][metric]
    return main[m]['ckpt'][ck][metric]
def ms(x, d=1):
    x = np.asarray(x, float); return f"{np.nanmean(x):.{d}f} ± {np.nanstd(x, ddof=1):.{d}f}"
def welch(a, b): return stats.ttest_ind(a, b, equal_var=False, nan_policy='omit').pvalue
COL = {'HBM': '#b0b0b0', 'CRR': '#b0b0b0', 'CRR-0': '#e0e0e0', 'SARL': '#b0b0b0', 'SARL-F': '#b0b0b0',
       'VDN': '#b0b0b0', 'IQL-GR': '#b0b0b0', 'AIRS': '#2e5d9e', 'AIRS-PS': '#6aa0d8'}
ORDER = ['HBM', 'CRR', 'CRR-0', 'SARL', 'SARL-F', 'VDN', 'IQL-GR', 'AIRS', 'AIRS-PS']
def fig2():
    ms_ = [m for m in ORDER if m in base or m in main]
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.6), dpi=200)
    for ax, (k, t) in zip(axs, [('ACC', '(a) ACC (%)'), ('ASR', '(b) ASR (%)'), ('DRT', '(c) DRT (ms)'), ('SD', '(d) SD (s)')]):
        v = [np.nanmean(per_seed(m, k)) for m in ms_]; e = [np.nanstd(per_seed(m, k), ddof=1) for m in ms_]
        ax.bar(range(len(ms_)), v, yerr=e, color=[COL[m] for m in ms_], capsize=2, edgecolor='k', lw=0.4)
        for i, m in enumerate(ms_):
            if m == 'CRR-0': ax.patches[i].set_hatch('///')
        ax.set_xticks(range(len(ms_))); ax.set_xticklabels(ms_, rotation=60, ha='right', fontsize=6.5)
        ax.set_title(t, fontsize=8); ax.set_ylim(bottom=0)
    plt.tight_layout(); plt.savefig('figs/fig2.png'); plt.close()
def fig3():
    fig, ax = plt.subplots(figsize=(5.6, 3), dpi=200)
    cols = {'AIRS': '#2e5d9e', 'AIRS-PS': '#6aa0d8', 'IQL-GR': '#d98c3f', 'SARL-F': '#5b9e5b', 'VDN': '#a05ba0', 'SARL': '#8b4b4b'}
    for m, c in cols.items():
        if m not in main: continue
        cur = main[m]['curve'][:FINAL]; w = 50; k = np.ones(w) / w
        sm = np.array([np.convolve(cur[:, s], k, 'valid') for s in range(cur.shape[1])])
        x = np.arange(sm.shape[1]) + w; mu, sd = sm.mean(0), sm.std(0, ddof=1)
        ax.plot(x, mu, color=c, lw=1, label=m); ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.15)
        ck = [e for e in sorted(main[m]['ckpt']) if e <= FINAL]
        ax.plot(ck, [main[m]['ckpt'][e]['CR'].mean() for e in ck], 'o', ms=3, color=c)
    ax.set_xlabel('Training episode'); ax.set_ylabel('Cumulative discounted reward (CR)')
    ax.legend(fontsize=6.5, ncol=3, loc='lower right'); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('figs/fig3.png'); plt.close()
if __name__ == '__main__':
    for m in ['HBM', 'CRR', 'CRR-0'] + list(main or {}):
        print(m.ljust(8), ' '.join(f"{k} {ms(per_seed(m, k), 3 if k == 'SD' else 1)}" for k in ['ACC', 'TMR', 'ASR', 'DRT', 'SD', 'SRS', 'ISO', 'UNN']))
    fig2(); fig3()
