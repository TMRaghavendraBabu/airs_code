# AIRS: decentralised MARL incident response in a digital-twin simulator

Simulator, learners, baselines and experiment scripts.

| File | Purpose |
|---|---|
| `airs_sim.py` | Vectorised DT simulator, AIRS / AIRS-PS / IQL-GR (`IQL`), tabular `VDN`, `SARL`, `HBM`, `CRR` baselines, training and evaluation drivers |
| `run_all.py` | Experiment suite (baselines, main comparison, ablations, reward weights, scaling); resumable; writes `results/*.pkl` |
| `aggregate.py` | Aggregation: mean ± SD over seeds, Welch tests, comparison and learning-curve figures |
| `bench.py` | Per-decision compute-time microbenchmark |
| `fig1.py` | Architecture figure |

## Run
```bash
pip install -r requirements.txt
python run_all.py      # roughly 1-2 h on one CPU core; progress in results/log.txt
python bench.py
python aggregate.py
```
Smoke test (about a minute):
```python
import numpy as np
from airs_sim import *
A = make_adj(4, 20, np.arange(4))
agent, out, curve = train(lambda S, N, r: IQL(S, N, r, gamma=0.9, share=True), A, 1, E=100, ckpts=(100,), eval_eps=10)
print({k: float(np.nanmean(v)) for k, v in out[100].items()})
```

## Scope
Tabular learners and baselines (AIRS, AIRS-PS, IQL-GR, VDN-style, SARL, SARL-F, HBM, CRR, CRR-0), horizon T = 200, N up to 100. **No deep-RL baselines** (IQL-DQN, QMIX, MAPPO) are included.

## License
MIT.
