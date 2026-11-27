"""Per-decision compute-time microbenchmark (microseconds)."""
import os, pickle, timeit, numpy as np
os.makedirs('results', exist_ok=True)
Q = np.random.rand(625, 5); s = 312
f1 = lambda: int(np.argmax(Q[s]))                       # per-node greedy lookup
Qs = np.random.rand(4 * 625 + 1, 5); h = np.random.rand(20)
def sarl():
    sc = np.where(h > 0.5, h, -1.0); t = int(sc.argmax()); return int(np.argmax(Qs[t]))
PB = np.array([1, 2, 2, 0]); f3 = lambda: PB[2]
r = {}
for k, f in [('node', f1), ('sarl', sarl), ('crr', f3)]:
    n = 200000; r[k] = timeit.timeit(f, number=n) / n * 1e6
print(r); pickle.dump(r, open('results/bench.pkl', 'wb'))
