"""
AIRS: decentralised MARL incident response in a simulated digital-twin (DT) network.
Reference implementation of the simulator, baselines and learners described in the paper.
Everything is vectorised over independent seeds (leading axis S) so that 10 independent
training runs advance in lock-step.  All randomness comes from numpy Generators.
"""
import numpy as np
import networkx as nx

# ----------------------------- constants (Table A1) -----------------------------
ACTS = ["isolate", "reconfigure", "access_control", "migrate", "no-op"]
NOOP = 4
COST = np.array([1.0, 0.5, 0.3, 0.7, 0.0])      # normalised response cost c(a)
DUR = np.array([15, 2, 0, 4, 0])                # steps a node is unavailable after the action
FAMS = ["DoS", "FDI", "MITM", "Malware"]
EFF = np.zeros((4, 5), bool)                    # effective-action sets per attack family
EFF[0, [1, 3]] = True                           # DoS     : reconfigure, migrate
EFF[1, [2, 0]] = True                           # FDI     : access control, isolate
EFF[2, [2, 1]] = True                           # MITM    : access control, reconfigure
EFF[3, [0, 3]] = True                           # Malware : isolate, migrate
PLAYBOOK = np.array([1, 2, 2, 0])               # CRR rules: type -> action
HD = np.array([0.04, 0.02, 0.02, 0.03])         # health loss per step per unit intensity
TD = np.array([0.0, 0.06, 0.06, 0.0])           # trust loss per step per unit intensity
STEP_MS = 20.0
THR_EDGES = np.array([0.05, 0.15, 0.30, 0.60])   # non-uniform threat-level bins (5 levels)
TIE = np.array([0, 0, 0, 0, 1e-6])               # ties resolved towards the no-op action
NS = 625                                        # local states: detector class (5) x health x threat x trust (5^3)
CONF = 0.05                                     # detector class mis-report probability


def lv(x):
    return np.minimum((x * 5).astype(np.int64), 4)


def make_adj(S, N, seeds):
    A = np.zeros((S, N, N), np.float32)
    for i in range(S):
        g = nx.connected_watts_strogatz_graph(N, 4, 0.1, seed=int(seeds[i]))
        A[i] = nx.to_numpy_array(g)
    return A


class Env:
    def __init__(self, A, seed, T=200, fn=0.0, fp=0.0, w=(10.0, 5.0, 2.0), gamma=0.99):
        self.S, self.N, _ = A.shape
        self.A = A
        self.AI = A + np.eye(self.N, dtype=np.float32)[None]
        self.deg1 = self.AI.sum(2)
        self.rng = np.random.default_rng(seed)
        self.T, self.fn, self.fp, self.w, self.gamma = T, fn, fp, w, gamma

    # ------------------------------------------------------------------ episode
    def reset(self):
        S, N, rng = self.S, self.N, self.rng
        self.t = 0
        z = lambda dt=np.float32: np.zeros((S, N), dt)
        self.a, self.tinj, self.h, self.k = z(), z(), np.ones((S, N), np.float32), np.ones((S, N), np.float32)
        self.fam = -np.ones((S, N), np.int8)
        self.u = z(np.int16)
        self.start, self.det, self.cont = (-np.ones((S, N), np.int32) for _ in range(3))
        self.onset = -np.ones((S, N), np.int32)
        self.int0, self.fam0 = z(), z(np.int8)
        scale = max(N // 20, 1)
        for s in range(S):
            n = int(rng.integers(1, 4)) * scale
            tg = rng.choice(N, n, replace=False)
            self.onset[s, tg] = rng.integers(0, 41, n)
            self.int0[s, tg] = rng.uniform(0.5, 1.0, n)
            self.fam0[s, tg] = rng.integers(0, 4, n)
        self.down = z()
        self.iso_ever = np.zeros((S, N), bool)
        self.acc_ok = np.zeros(S)
        self.acc_n = np.zeros(S)
        self.unneeded = np.zeros(S)
        self.ret = np.zeros(S)
        self.n_actions = np.zeros(S)

    def observe(self):
        S, N, rng = self.S, self.N, self.rng
        thr = np.clip(self.a + 0.02 * rng.standard_normal((S, N)), 0, 0.999)
        att = self.a > 0.05
        d = (att & (rng.random((S, N)) >= self.fn)) | (~att & (rng.random((S, N)) < self.fp))
        first = att & d & (self.det < 0)
        self.det[first] = self.t
        active = np.einsum("sij,sj->si", self.AI, d.astype(np.float32)) > 0
        rnd = rng.integers(0, 4, (S, N))
        rtype = np.where(att & d, np.where(rng.random((S, N)) < CONF, rnd, self.fam), rnd)
        cls = np.where(d, rtype + 1, 0)
        sidx = cls * 125 + lv(self.h) * 25 + np.searchsorted(THR_EDGES, thr) * 5 + lv(self.k)
        return dict(s=sidx, d=d, active=active, thr=thr, rtype=rtype)

    def step(self, act):
        S, N, rng = self.S, self.N, self.rng
        al, be, de = self.w
        a, fam = self.a, self.fam
        att = a > 0.05
        famc = np.maximum(fam, 0).astype(np.int64)
        eff = EFF[famc, act] & att
        resp = (act != NOOP) & att                      # response decisions on attacked nodes
        self.acc_n += resp.sum(1)
        self.acc_ok += (eff & resp).sum(1)
        self.unneeded += ((act != NOOP) & ~att).sum(1)
        self.n_actions += (act != NOOP).sum(1)
        self.iso_ever |= (act == 0)
        succ = eff & (rng.random((S, N)) < 0.9)
        a = np.where(succ, a * 0.4, a).astype(np.float32)
        self.u = np.maximum(self.u, DUR[act]).astype(np.int16)
        a = np.where(a <= 0.05, 0.0, a).astype(np.float32)
        fin = (a == 0) & (fam >= 0) & (self.cont < 0)
        self.cont[fin] = self.t
        # damage / recovery
        avail = self.u == 0
        dm = (a > 0) & avail
        self.h = np.clip(self.h - np.where(dm, HD[famc] * a, 0) + np.where(a == 0, 0.02, 0), 0, 1).astype(np.float32)
        self.k = np.clip(self.k - np.where(dm, TD[famc] * a, 0) + np.where(a == 0, 0.02, 0), 0, 1).astype(np.float32)
        # malware lateral movement
        inf = (fam == 3) & (a > 0.05) & avail
        lg = np.einsum("sij,sj->si", self.A, np.log1p(-0.05 * a * inf))
        p = 1 - np.exp(lg)
        new = (self.tinj == 0) & avail & (rng.random((S, N)) < p)
        a = np.where(new, 0.5, a).astype(np.float32)
        fam = np.where(new, 3, fam).astype(np.int8)
        self.tinj = self.tinj + np.where(new, 0.5, 0).astype(np.float32)
        self.start[new] = self.t
        # scheduled onsets
        m = (self.onset == self.t) & (self.tinj == 0)
        a = np.where(m, self.int0, a).astype(np.float32)
        fam = np.where(m, self.fam0, fam).astype(np.int8)
        self.tinj = self.tinj + np.where(m, self.int0, 0).astype(np.float32)
        self.start[m] = self.t
        self.a, self.fam = a, fam
        unav = (self.u > 0) | (self.h < 0.3)
        self.down += unav
        self.u = np.maximum(self.u - 1, 0).astype(np.int16)
        # rewards
        cst = COST[act]
        Tres, Tt = a.sum(1), self.tinj.sum(1)
        M = np.where(Tt > 0, np.clip(1 - Tres / np.maximum(Tt, 1e-9), 0, 1), 1.0)
        D, C = unav.mean(1), cst.mean(1)
        Rg = al * M - be * D - de * C
        self.ret += (self.gamma ** self.t) * Rg
        Tri = np.einsum("sij,sj->si", self.AI, a)
        Tti = np.einsum("sij,sj->si", self.AI, self.tinj)
        Mi = np.where(Tti > 0, np.clip(1 - Tri / np.maximum(Tti, 1e-9), 0, 1), 1.0)
        Di = np.einsum("sij,sj->si", self.AI, unav.astype(np.float32)) / self.deg1
        Ci = np.einsum("sij,sj->si", self.AI, cst.astype(np.float32)) / self.deg1
        Ri = al * Mi - be * Di - de * Ci
        self.t += 1
        return Rg - al, Ri - al            # constant shift of -alpha (policy-invariant, see Sec. 3.4)

    def metrics(self):
        aff = self.tinj > 0
        na = np.maximum(aff.sum(1), 1)
        cont = aff & (self.cont >= 0)
        dwell = np.where(self.cont >= 0, self.cont - self.start, 10 ** 6)
        valid = cont & (self.det >= 0) & (self.det <= self.cont)
        drt = np.where(valid.sum(1) > 0, ((self.cont - self.det) * valid).sum(1) / np.maximum(valid.sum(1), 1) * STEP_MS, np.nan)
        rec = aff & (self.a == 0) & (self.h >= 0.8) & (self.u == 0)
        return dict(
            ACC=100 * self.acc_ok / np.maximum(self.acc_n, 1),
            TMR=100 * cont.sum(1) / na,
            ASR=100 * (aff & (dwell > 25)).sum(1) / na,
            DRT=drt,
            SD=self.down.mean(1) * STEP_MS / 1000.0,
            SRS=100 * rec.sum(1) / na,
            CR=self.ret.copy(),
            ISO=100 * self.iso_ever.mean(1),
            UNN=self.unneeded.copy(),
        )


# ------------------------------------------------------------------ learners
def apply_updates(Qf, key, delta, eta):
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    sm = np.bincount(inv, weights=delta, minlength=len(uk))
    Qf[uk] += eta * sm / cnt


class IQL:
    """Independent tabular Q-learning agents (AIRS).  reward in {'nbr','global'},
    share=True gives one Q-table shared by all nodes (factored centralised-training baseline)."""
    name = "AIRS"

    def __init__(self, S, N, rng, reward="nbr", share=False, replay=True, gate=True,
                 eta=0.1, gamma=0.99, B=32, cap=10000):
        self.S, self.N, self.rng = S, N, rng
        self.reward, self.share, self.replay, self.gate = reward, share, replay, gate
        self.eta, self.gamma, self.B, self.cap = eta, gamma, B, cap
        Qn = 1 if share else N
        self.Q = np.zeros((S * Qn, NS, 5))
        self.Qf = self.Q.reshape(-1)
        self.qrow = (np.arange(S)[:, None] * Qn + (np.zeros(N, np.int64) if share else np.arange(N))[None, :])
        R = S * N
        self.qrow_f = self.qrow.ravel()
        if replay:
            self.bs = np.zeros((R, cap), np.int16)
            self.ba = np.zeros((R, cap), np.int8)
            self.br = np.zeros((R, cap), np.float32)
            self.bs2 = np.zeros((R, cap), np.int16)
            self.pos = np.zeros(R, np.int64)
            self.cnt = np.zeros(R, np.int64)

    def begin(self):
        pass

    def act(self, obs, eps):
        q = self.Q[self.qrow, obs["s"]]
        g = np.argmax(q + TIE, -1)
        if eps > 0:
            ex = self.rng.random(g.shape) < eps
            g = np.where(ex, self.rng.integers(0, 5, g.shape), g)
        act_mask = obs["active"] if self.gate else np.ones_like(obs["active"])
        return np.where(act_mask, g, NOOP)

    def learn(self, obs, act, R, obs2):
        Rg, Ri = R
        mask = (obs["active"] if self.gate else np.ones_like(obs["active"])).ravel()
        r = (Ri if self.reward == "nbr" else np.repeat(Rg[:, None], self.N, 1)).ravel()
        s, a, s2 = obs["s"].ravel(), act.ravel(), obs2["s"].ravel()
        ridx = np.nonzero(mask)[0]
        if len(ridx) == 0:
            return
        if not self.replay:
            qr = self.qrow_f[ridx]
            tgt = r[ridx] + self.gamma * self.Q[qr, s2[ridx]].max(-1)
            cur = self.Q[qr, s[ridx], a[ridx]]
            apply_updates(self.Qf, (qr * NS + s[ridx]) * 5 + a[ridx], tgt - cur, self.eta)
            return
        p = self.pos[ridx]
        self.bs[ridx, p], self.ba[ridx, p], self.br[ridx, p], self.bs2[ridx, p] = s[ridx], a[ridx], r[ridx], s2[ridx]
        self.pos[ridx] = (p + 1) % self.cap
        self.cnt[ridx] = np.minimum(self.cnt[ridx] + 1, self.cap)
        j = (self.rng.random((len(ridx), self.B)) * self.cnt[ridx, None]).astype(np.int64)
        bs, ba, br, bs2 = (x[ridx[:, None], j] for x in (self.bs, self.ba, self.br, self.bs2))
        qr = self.qrow_f[ridx][:, None]
        bs, ba, bs2 = bs.astype(np.int64), ba.astype(np.int64), bs2.astype(np.int64)
        tgt = br + self.gamma * self.Q[qr, bs2].max(-1)
        cur = self.Q[qr, bs, ba]
        apply_updates(self.Qf, ((qr * NS + bs) * 5 + ba).ravel(), (tgt - cur).ravel(), self.eta)


class VDN:
    """Tabular value-decomposition (VDN-style): Q_tot = sum_i Q_i, trained with one joint TD error."""
    name = "VDN"

    def __init__(self, S, N, rng, eta=0.1, gamma=0.99, B=32, cap=10000):
        self.S, self.N, self.rng, self.eta, self.gamma, self.B, self.cap = S, N, rng, eta, gamma, B, cap
        self.Q = np.zeros((S * N, NS, 5))
        self.Qf = self.Q.reshape(-1)
        self.qrow = np.arange(S * N).reshape(S, N)
        self.Sb = np.zeros((S, cap, N), np.int16)
        self.Ab = np.zeros((S, cap, N), np.int8)
        self.Mb = np.zeros((S, cap, N), bool)
        self.S2b = np.zeros((S, cap, N), np.int16)
        self.Rb = np.zeros((S, cap), np.float32)
        self.pos = np.zeros(S, np.int64)
        self.cnt = np.zeros(S, np.int64)

    def begin(self):
        pass

    def act(self, obs, eps):
        q = self.Q[self.qrow, obs["s"]]
        g = np.argmax(q + TIE, -1)
        if eps > 0:
            g = np.where(self.rng.random(g.shape) < eps, self.rng.integers(0, 5, g.shape), g)
        return np.where(obs["active"], g, NOOP)

    def learn(self, obs, act, R, obs2):
        Rg, _ = R
        sidx = np.nonzero(obs["active"].any(1))[0]
        if len(sidx) == 0:
            return
        p = self.pos[sidx]
        self.Sb[sidx, p], self.Ab[sidx, p], self.Mb[sidx, p] = obs["s"][sidx], act[sidx], obs["active"][sidx]
        self.S2b[sidx, p], self.Rb[sidx, p] = obs2["s"][sidx], Rg[sidx]
        self.pos[sidx] = (p + 1) % self.cap
        self.cnt[sidx] = np.minimum(self.cnt[sidx] + 1, self.cap)
        j = (self.rng.random((len(sidx), self.B)) * self.cnt[sidx, None]).astype(np.int64)
        si = sidx[:, None]
        Sj, Aj, Mj, S2j, Rj = (x[si, j] for x in (self.Sb, self.Ab, self.Mb, self.S2b, self.Rb))
        Sj, Aj, S2j = Sj.astype(np.int64), Aj.astype(np.int64), S2j.astype(np.int64)
        qr = self.qrow[sidx][:, None, :]
        cur = self.Q[qr, Sj, Aj]
        nxt = self.Q[qr, S2j].max(-1)
        qsum = (cur * Mj).sum(-1)
        nsum = (nxt * Mj).sum(-1)
        dl = Rj + self.gamma * nsum - qsum
        nact = np.maximum(Mj.sum(-1), 1)
        per = (dl / nact)[..., None] * np.ones_like(cur)
        key = (qr * NS + Sj) * 5 + Aj
        keep = Mj
        apply_updates(self.Qf, key[keep], per[keep], self.eta)


class SARL:
    """Single centralised Q-learning agent: one action per step, applied to the most threatened
    detected node, observing the global state with a one-step collection delay."""
    name = "SARL"

    def __init__(self, S, N, rng, eta=0.1, gamma=0.99, B=32, cap=10000):
        self.S, self.N, self.rng, self.eta, self.gamma, self.B, self.cap = S, N, rng, eta, gamma, B, cap
        self.Q = np.zeros((S, 4 * NS + 1, 5))
        self.Qf = self.Q.reshape(-1)
        self.bs = np.zeros((S, cap), np.int16)
        self.ba = np.zeros((S, cap), np.int8)
        self.br = np.zeros((S, cap), np.float32)
        self.bs2 = np.zeros((S, cap), np.int16)
        self.pos = np.zeros(S, np.int64)
        self.cnt = np.zeros(S, np.int64)
        self.prev = None

    def begin(self):
        self.prev = None
        self.cur_state = None

    def feat(self, ob):
        if ob is None:
            return np.full(self.S, 4 * NS), np.zeros(self.S, np.int64)
        sc = np.where(ob["d"], ob["thr"], -1.0)
        tgt = sc.argmax(1)
        any_d = ob["d"].any(1)
        nd = np.minimum(ob["d"].sum(1), 3)
        st = nd * NS + ob["s"][np.arange(self.S), tgt]
        return np.where(any_d, st, 4 * NS), tgt

    def act(self, obs, eps):
        st, tgt = self.feat(self.prev)
        self.st, self.tgt = st, tgt
        g = np.argmax(self.Q[np.arange(self.S), st] + TIE, -1)
        if eps > 0:
            g = np.where(self.rng.random(self.S) < eps, self.rng.integers(0, 5, self.S), g)
        self.valid = st != 4 * NS
        g = np.where(self.valid, g, NOOP)
        self.g = g
        out = np.full((self.S, self.N), NOOP, np.int64)
        out[np.arange(self.S), tgt] = g
        self.prev = obs
        return out

    def learn(self, obs, act, R, obs2):
        Rg, _ = R
        s2, _ = self.feat(obs)           # state the agent will see at the next decision (obs just before the step)
        idx = np.nonzero(self.valid)[0]
        if len(idx) == 0:
            return
        p = self.pos[idx]
        self.bs[idx, p], self.ba[idx, p], self.br[idx, p], self.bs2[idx, p] = self.st[idx], self.g[idx], Rg[idx], s2[idx]
        self.pos[idx] = (p + 1) % self.cap
        self.cnt[idx] = np.minimum(self.cnt[idx] + 1, self.cap)
        j = (self.rng.random((len(idx), self.B)) * self.cnt[idx, None]).astype(np.int64)
        ii = idx[:, None]
        bs, ba, br, bs2 = (x[ii, j] for x in (self.bs, self.ba, self.br, self.bs2))
        bs, ba, bs2 = bs.astype(np.int64), ba.astype(np.int64), bs2.astype(np.int64)
        tgt = br + self.gamma * self.Q[ii, bs2].max(-1)
        cur = self.Q[ii, bs, ba]
        apply_updates(self.Qf, ((ii * (4 * NS + 1) + bs) * 5 + ba).ravel(), (tgt - cur).ravel(), self.eta)


class HBM:
    """Threshold heuristic: when triggered, isolate if the local threat level >= 2, else reconfigure."""
    name = "HBM"

    def __init__(self, S, N, rng, **kw):
        pass

    def begin(self):
        pass

    def act(self, obs, eps):
        thr_lv = (obs["s"] % 125) // 5
        a = np.where(thr_lv >= 3, 0, 1)
        return np.where(obs["active"], a, NOOP)

    def learn(self, *a):
        pass


class CRR:
    """Centralised rule-based responder: playbook lookup on the detector's type report,
    delayed by `delay` steps for state collection and orchestration (modelled, 60 ms)."""
    name = "CRR"

    def __init__(self, S, N, rng, delay=3, **kw):
        self.delay = delay
        self.q = []

    def begin(self):
        self.q = []

    def act(self, obs, eps):
        self.q.append((obs["d"].copy(), obs["rtype"].copy()))
        if len(self.q) <= self.delay:
            return np.full(obs["d"].shape, NOOP)
        d, rt = self.q.pop(0)
        return np.where(d, PLAYBOOK[rt], NOOP)

    def learn(self, *a):
        pass


# ------------------------------------------------------------------ drivers
def run_episode(env, agent, eps, learn):
    env.reset()
    agent.begin()
    obs = env.observe()
    for _ in range(env.T):
        act = agent.act(obs, eps)
        R = env.step(act)
        obs2 = env.observe()
        if learn:
            agent.learn(obs, act, R, obs2)
        obs = obs2
    return env.metrics()


def evaluate(A, agent, seed, episodes=100, T=200, fn=0.0, fp=0.0, w=(10., 5., 2.)):
    env = Env(A, seed, T=T, fn=fn, fp=fp, w=w)
    res = {}
    for _ in range(episodes):
        m = run_episode(env, agent, 0.0, False)
        for k, v in m.items():
            res.setdefault(k, []).append(v)
    return {k: np.nanmean(np.array(v), 0) for k, v in res.items()}      # per-seed means


def train(make_agent, A, seed, E=2000, T=200, ckpts=(250, 500, 1000, 1500, 2000), eval_eps=100,
          w=(10., 5., 2.), log=None):
    S, N, _ = A.shape
    rng = np.random.default_rng(seed + 1)
    agent = make_agent(S, N, rng)
    env = Env(A, seed + 2, T=T, w=w)
    curve = np.zeros((E, S))
    out = {}
    for ep in range(E):
        eps = max(0.05, 0.995 ** ep)
        m = run_episode(env, agent, eps, True)
        curve[ep] = m["CR"]
        if (ep + 1) in ckpts:
            out[ep + 1] = evaluate(A, agent, 10_000 + seed, eval_eps, T, w=w)
            if log:
                log(f"  ep {ep+1}: ACC {out[ep+1]['ACC'].mean():.1f} TMR {out[ep+1]['TMR'].mean():.1f} "
                    f"SD {out[ep+1]['SD'].mean():.2f} CR {out[ep+1]['CR'].mean():.0f}")
    return agent, out, curve
