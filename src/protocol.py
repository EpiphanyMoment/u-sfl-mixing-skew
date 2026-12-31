"""Shared linear maps and client-side transformations."""

import itertools
import networkx as nx
import numpy as np
import torch as T
from torch.nn import functional as F

dev = "cpu"


def mat(seed, key):
    r = np.random.default_rng([seed, key, 314159])
    o = r.permutation(3)
    v = r.choice([-1.0, 1.0], size=3)
    while abs(v.sum()) == 3:
        v = r.choice([-1.0, 1.0], size=3)
    maj = v == np.sign(v.sum())
    A = np.zeros((3, 3))
    A[maj] = r.uniform(0.5, 1.5, (2, 3)) * [0.12, 0.3, 0.3]
    A[~maj] = A[maj].sum(0)
    A[int(r.choice(np.flatnonzero(v > 0))), 0] += 1
    t = np.deg2rad(r.uniform(15.0, 40.0) * r.choice([-1.0, 1.0]))
    K = np.array([[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]) / np.sqrt(3)
    B = np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)
    C = B @ A[:, o]
    w = np.linalg.solve(B.T, v)
    a = np.ones(3) / np.sqrt(3)
    b = w - a * (a @ w)
    b /= np.linalg.norm(b)
    J = np.outer(a, b) - np.outer(b, a)
    t = -np.arcsin(v.sum() / 3)
    R = np.eye(3) + np.sin(t) * J + (1 - np.cos(t)) * (J @ J)
    C, w = R @ C, R @ w
    z = a @ C
    u = z.copy()
    f = o == 0
    u[f] *= 0.75
    u[~f] *= np.sqrt(1 + (1 - 0.75**2) * (z[f] @ z[f]) / (z[~f] @ z[~f]))
    C += np.outer(a, u - z)
    assert max(abs(w.sum()), np.max(abs(w @ C - f))) < 1e-10
    return (
        T.tensor(o, device=dev),
        T.tensor(C, dtype=T.float, device=dev),
        T.tensor(w, dtype=T.float, device=dev),
        int(np.argmax(f)),
    )


def mix(C, h):
    return (C @ h.flatten(1)).reshape(len(C), *h.shape[1:])


@T.no_grad()
def exact(p):
    ij = p.abs().argmin(dim=0, keepdim=True)
    a = p.clone()
    a.scatter_(0, ij, 0.0)
    a.scatter_(0, ij, -a.double().sum(0, keepdim=True).float())
    bad = a.double().sum(0) != 0
    if bad.any():
        v = p[:, bad].double()
        step = T.exp2(T.floor(T.log2(v.abs().amax(0).clamp_min(1e-100))) - 21)
        r = (v[:2] / step).round() * step
        a[:, bad] = T.cat([r, -r.sum(0, keepdim=True)]).float()
    assert (a.double().sum(0) == 0).all()
    return a


def matching(C, kind, order):
    n = len(C)
    order = list(map(int, order))
    w = np.rint(C * 1e12).astype(np.int64)
    graph = nx.Graph()
    graph.add_nodes_from(order)
    sign = 1 if kind == "near" else -1
    for i, j in itertools.combinations(order, 2):
        graph.add_edge(i, j, weight=sign * int(w[i, j]))
    pairs = nx.max_weight_matching(graph, maxcardinality=True)
    assert len(pairs) * 2 == n
    J = np.empty(n, dtype=np.int64)
    for i, j in pairs:
        J[i] = j
        J[j] = i
    assert (J[J] == np.arange(n)).all() and (J != np.arange(n)).all()
    return J


def draws(n, gen):
    perm = T.randperm(n, device=dev, generator=gen)
    j = perm.reshape(-1, 2).flip(1).flatten()[perm.argsort()]
    eps = T.randint(0, 2, (n, 1), generator=gen, device=dev).double() * 2 - 1
    return j, eps


def make(m, X, Q, j, eps, kind):
    if kind == "Keep":
        return Q
    k = F.normalize(m[2].double(), dim=0)
    h = F.normalize(T.linalg.cross(k, T.ones_like(k)), dim=0)
    n = len(j)
    v = T.where(T.arange(n, device=dev)[:, None] < j[:, None], eps, -eps[j])
    assert (v == -v[j]).all()
    H = X.flatten(2).double()
    z = H[0]
    mean = Q.double().flatten(2).mean(0)
    if kind == "SharedMean":
        mean = (mean + mean[j]) * 0.5
    if kind == "Aux":
        c = m[1].double().mean(0)
        b = c.clone()
        b[m[3]] = 0
        b *= c.norm() / b.norm()
        mean = (b @ H[m[0]].flatten(1)).reshape_as(z)
    out = (
        mean[None]
        + (k[:, None, None] * z[None] + h[:, None, None] * (z[j] * v)[None]) / m[2].double().norm()
    )
    return out.float().reshape_as(Q)


def rotate(m, X, Qbase, j, eps, angle_seed):
    w = m[2].double()
    d = w.norm()
    k = w / d
    h = F.normalize(T.linalg.cross(k, T.ones_like(k)), dim=0)
    v = T.where(T.arange(32, device=dev)[:, None] < j[:, None], eps, -eps[j])
    theta = (
        T.rand(
            32,
            device=dev,
            generator=T.Generator(device=dev).manual_seed(angle_seed),
            dtype=T.double,
        )
        * 2
        * np.pi
    )
    u = k[:, None] * theta.cos() + h[:, None] * theta.sin()
    b = h[:, None] * theta.cos() - k[:, None] * theta.sin()
    mean = Qbase.double().mean(0)
    xx = X[0].double().flatten(1)
    Q = (
        (
            mean.flatten(1)[None]
            + (u[:, :, None] * xx[None] + b[:, :, None] * v[None] * xx[j][None]) / d
        )
        .float()
        .reshape_as(Qbase)
    )
    Dk = (u * d).float()[:, :, None, None, None]
    return Q, Dk, b, d, v


@T.no_grad()
def encode(t, ctx, j):
    dk, b, d, v = ctx
    u = t.double().flatten(1)
    P = 0.5 * (dk.double().flatten(2) * u[None] + b[:, :, None] * (d * v * u[j])[None])
    return exact(P.float().reshape(3, *t.shape))


def dual(Y, ctx, j):
    dk, b, d, v = ctx
    other = (b * d * v.T).float()[:, :, None, None, None]
    return ((Y * dk).sum(0) + (Y * other).sum(0)[j]) * 0.5


def skew(x, seed, key):
    gen = T.Generator(device=x.device).manual_seed(seed * 100000000 + key + 322104)
    q = T.linalg.qr(T.randn((32, 32), device=x.device, generator=gen, dtype=T.double))[0]
    signs = (T.randint(2, (16, 1), generator=gen, device=x.device) * 2 - 1).double()
    l = q[:, ::2]
    r = q[:, 1::2]
    return l @ (signs * (r.T @ x)) - r @ (signs * (l.T @ x))


def long_plan(seed, y, t, u):
    rng = np.random.default_rng([seed, 4187])
    pref = rng.dirichlet([0.5] * 4, size=10)
    slots = np.full(4, 9216)
    lst = [[] for i in range(4)]
    for i in rng.permutation(t):
        p = pref[y[i]] * slots
        c = int(rng.choice(4, p=p / p.sum()))
        slots[c] -= 1
        lst[c].append(i)
    ids = np.array([rng.permutation(a) for a in lst])
    su = rng.permutation(u).reshape(4, -1)
    assert np.array_equal(np.sort(ids.ravel()), np.sort(t))
    for e in range(8):
        parts = []
        for c, a in enumerate(ids):
            ts = np.concatenate(
                [
                    rng.permutation(a[:2304]).reshape(9, 8, 32),
                    rng.permutation(a[2304:]).reshape(9, 24, 32),
                ],
                axis=1,
            ).reshape(-1, 32)
            parts.append(
                [
                    (
                        41000000 + e * 2000 + c * 300 + j,
                        np.vstack([z, rng.choice(su[c], (2, 32), replace=False)]),
                    )
                    for j, z in enumerate(ts)
                ]
            )
        yield [[part[j : j + 32] for part in parts] for j in range(0, 288, 32)]


def rotation(k):
    gen = T.Generator(device=dev).manual_seed(k + 815110)
    k0 = T.randn(32, 32, generator=gen, device=dev, dtype=T.double)
    k0[:, 0] = 1
    U = T.linalg.qr(k0)[0]
    I = T.eye(32, device=dev, dtype=T.double)
    D = I.clone()
    c = 14 / 15
    sn = (1 - c * c) ** 0.5
    D[2:, 2:] = T.kron(
        T.eye(15, device=dev, dtype=T.double),
        T.tensor([[c, -sn], [sn, c]], device=dev, dtype=T.double),
    )
    R = U @ D @ U.T
    assert max((R.T @ R - I).norm(), (R.sum(1) - 1).norm(), abs((R - I).square().sum() - 4)) < 1e-10
    return R.float()


def turn(R, x):
    return (R @ x.flatten(1)).view_as(x)
