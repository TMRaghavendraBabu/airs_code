import os; os.makedirs("results", exist_ok=True)
import time, pickle, numpy as np, sys
from airs_sim import *
G = 0.9
SM = 10
SEEDS = np.arange(SM) + 100
A = make_adj(SM, 20, SEEDS)
LOG = open('results/log.txt', 'a')
def log(m):
    LOG.write(m + '\n'); LOG.flush()
def save(name, obj):
    pickle.dump(obj, open(f'results/{name}.pkl', 'wb'))
NOISE = {'none': (0., 0.), 'moderate': (0.2, 0.02), 'high': (0.5, 0.05)}

import os
# ---------- stage 1: non-learning baselines
t0 = time.time()
base = {}
SKIPB = os.path.exists('results/baselines.pkl')
for nm, mk in [] if SKIPB else [('HBM', lambda S, N, r: HBM(S, N, r)), ('CRR', lambda S, N, r: CRR(S, N, r)),
               ('CRR-0', lambda S, N, r: CRR(S, N, r, delay=0))]:
    ag = mk(SM, 20, np.random.default_rng(0))
    base[nm] = {k: evaluate(A, ag, 10_000, 100, fn=f, fp=p) for k, (f, p) in NOISE.items()}
    log(f'baseline {nm} done {time.time()-t0:.0f}s')
if not SKIPB: save('baselines', base)

# ---------- stage 2: main methods
E = 2000
CK = (500, 1000, 1500, 2000)
methods = [
    ('AIRS',    lambda S, N, r: IQL(S, N, r, gamma=G)),
    ('AIRS-PS', lambda S, N, r: IQL(S, N, r, gamma=G, share=True)),
    ('IQL-GR',  lambda S, N, r: IQL(S, N, r, gamma=G, reward='global')),
    ('SARL-F',  lambda S, N, r: IQL(S, N, r, gamma=G, reward='global', share=True)),
    ('VDN',     lambda S, N, r: VDN(S, N, r, gamma=G)),
    ('SARL',    lambda S, N, r: SARL(S, N, r, gamma=G)),
]
import os
main = pickle.load(open('results/main.pkl','rb')) if os.path.exists('results/main.pkl') else {}
for nm, mk in methods:
    if nm in main: continue
    t = time.time()
    log(f'train {nm}')
    ag, out, curve = train(mk, A, 7, E=E, ckpts=CK, log=log)
    noise = {k: evaluate(A, ag, 10_000, 100, fn=f, fp=p) for k, (f, p) in NOISE.items()}
    main[nm] = dict(ckpt=out, curve=curve, noise=noise, wall=time.time() - t)
    log(f'{nm} done {time.time()-t:.0f}s')
    save('main', main)

# ---------- stage 3: ablations on AIRS-PS (5 seeds)
S5 = 5
A5 = make_adj(S5, 20, np.arange(S5) + 100)
abl = {}
for nm, mk in [('AIRS-PS', lambda S, N, r: IQL(S, N, r, gamma=G, share=True)),
               ('no replay', lambda S, N, r: IQL(S, N, r, gamma=G, share=True, replay=False)),
               ('trigger off', lambda S, N, r: IQL(S, N, r, gamma=G, share=True, gate=False)),
               ('global reward', lambda S, N, r: IQL(S, N, r, gamma=G, share=True, reward='global'))]:
    log(f'ablation {nm}')
    ag, out, curve = train(mk, A5, 21, E=600, ckpts=(600,), log=log)
    abl[nm] = out[600]
    save('ablation', abl)

# ---------- stage 4: reward-weight sensitivity (AIRS-PS)
wres = {}
for w in [(10., 5., 2.), (10., 10., 5.), (10., 1., 0.5)]:
    log(f'weights {w}')
    ag, out, curve = train(lambda S, N, r: IQL(S, N, r, gamma=G, share=True), A5, 31, E=600, ckpts=(600,), w=w, log=log)
    wres[w] = out[600]
    save('weights', wres)

# ---------- stage 5: scalability
sc = {}
S3 = 3
for N in (50, 100):
    A3 = make_adj(S3, N, np.arange(S3) + 100)
    sc[N] = {}
    for nm, mk in [('AIRS-PS', lambda S, n, r: IQL(S, n, r, gamma=G, share=True)),
                   ('SARL', lambda S, n, r: SARL(S, n, r, gamma=G))]:
        t = time.time()
        ag, out, curve = train(mk, A3, 41, E=200, ckpts=(200,), eval_eps=30, log=log)
        train_s = time.time() - t
        # decision time per step for the whole system (serial, vectorised over seeds)
        env = Env(A3, 5); env.reset(); ag.begin(); ob = env.observe(); tt = 0.
        for _ in range(100):
            t1 = time.perf_counter(); act = ag.act(ob, 0.0); tt += time.perf_counter() - t1
            env.step(act); ob = env.observe()
        sc[N][nm] = dict(res=out[200], train_s=train_s, act_ms=tt / 100 * 1000 / S3)
        log(f'scale N={N} {nm} {train_s:.0f}s')
    for nm, mk in [('HBM', lambda S, n, r: HBM(S, n, r)), ('CRR', lambda S, n, r: CRR(S, n, r))]:
        ag = mk(S3, N, None)
        sc[N][nm] = dict(res=evaluate(A3, ag, 10_000, 50), train_s=0, act_ms=0)
    save('scaling', sc)
log('ALL DONE')
