"""Architecture figure (Fig. 1)."""
import os; os.makedirs('figs', exist_ok=True)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family'] = 'DejaVu Serif'
fig, ax = plt.subplots(figsize=(7.2, 3.5), dpi=200); ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off')
def box(x, y, w, h, txt, fc, fs=6.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.2', fc=fc, ec='#444', lw=0.8))
    ax.text(x + w / 2, y + h / 2, txt, ha='center', va='center', fontsize=fs)
def arr(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=7, lw=0.8, color='#333'))
for t, c, y in [('Physical layer\nIoT devices, sensors, actuators', '#dff0d8', 40), ('Digital twin layer\nstate synchronisation', '#dde1f7', 30),
                ('Communication layer\ndata exchange', '#fbe5d0', 20), ('Security control layer\nMARL agents (one per node)', '#f6d1dc', 10)]:
    box(1, y, 26, 7, t, c)
for y in (40, 30, 20): arr(14, y, 14, y - 3)
box(33, 38, 20, 8, 'Anomaly detector\nbinary trigger $d_t^i$\nthreat class $c_t^i$', '#fff4c2')
box(33, 22, 20, 8, 'Local observation\n$o_t^i=(c,h,\\theta,\\kappa)$', '#f6d1dc')
box(59, 22, 18, 8, 'Agent $i$\n$Q_i(o,a)$, $\\epsilon$-greedy', '#f6d1dc')
box(82, 22, 16, 8, 'Action $a_t^i$\n(5 responses)', '#f6d1dc')
box(82, 8, 16, 8, 'Q-update\n(replay, Eq. 9)', '#f6d1dc')
box(59, 8, 18, 8, 'Reward $R_t^i$\n(Eqs. 5-7)', '#f6d1dc')
arr(27, 43, 33, 42); arr(27, 33.5, 33, 26.5); arr(43, 38, 43, 30); arr(53, 26, 59, 26); arr(77, 26, 82, 26)
arr(90, 22, 90, 16); arr(82, 12, 77, 12); arr(59, 12, 53, 24)
ax.text(66, 3.2, 'response actions applied to the DT environment (isolate, reconfigure, access control, migrate)', fontsize=6, ha='center', style='italic')
ax.plot([90, 27], [5.2, 5.2], color='#333', lw=0.8); arr(90, 8, 90, 5.2); arr(27, 5.2, 27, 10)
ax.add_patch(FancyBboxPatch((31, 6), 68, 43, boxstyle='round,pad=0.2', fc='none', ec='#666', lw=0.8, ls='--'))
ax.text(65, 50.2, 'MARL module (decentralised execution; trigger-gated learning)', fontsize=6.8, ha='center')
plt.savefig('figs/fig1.png', bbox_inches='tight')
