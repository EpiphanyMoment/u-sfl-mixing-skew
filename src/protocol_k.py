"""Forward mixing, decoding and the adjoint gradient encoder.

Q_i = 1 m_i^T + sum_{r=0}^{k-2} sign[i,r] u_{i,r} x_{content[i,r]}^T / d
  * content[i,0] = i (own target); content[i,1..k-2] = the other k-2 members of i's group
    (far-groups of size k-1 among the 32 targets of the batch)
  * u_{i,0..k-2}: orthonormal basis of the zero-sum subspace of R^k, randomly rotated per row
    (u_{i,0} = rotation of w/d, the decoder direction)
  * m_i: group-averaged shared mean of the k mixed streams
Decoder:  z_i = d/(k-1) * sum_{(row,r): content[row,r]=i} sign[row,r] (u_{row,r} . Y_row)
Encoder:  P_row = d/(k-1) * sum_r sign[row,r] u_{row,r} H_{content[row,r]}   (adjoint of the decoder)
k = 3 reduces to the locked construction (pairs, 2-D rotation, same dual/encode).
"""

import numpy as np
import torch as T
from torch.nn import functional as F
import protocol as p


def zero_sum_basis(k, w, seed=0, dtype=T.float64, device="cpu"):
    """K (k x (k-1)) orthonormal basis of the zero-sum subspace with K[:,0] = w/|w|."""
    w = w - w.mean()
    w = w / w.norm()  # robust to float32 w (locked mat)
    ones = T.ones(k, dtype=dtype, device=device)
    P0 = T.eye(k, dtype=dtype, device=device) - ones[:, None] @ ones[None, :] / k
    g = T.randn(
        k,
        k - 1,
        generator=T.Generator(device=device).manual_seed(int(seed)),
        dtype=dtype,
        device=device,
    )
    Q, _ = T.linalg.qr(P0 @ g)
    q1 = Q.T @ (w / w.norm())
    e1 = T.zeros(k - 1, dtype=dtype, device=device)
    e1[0] = 1
    u = q1 - e1
    H = (
        T.eye(k - 1, dtype=dtype, device=device)
        if u.norm() < 1e-12
        else T.eye(k - 1, dtype=dtype, device=device)
        - 2 * (u / u.norm())[:, None] @ (u / u.norm())[None, :]
    )
    K = Q @ H
    assert (K.T @ K - T.eye(k - 1, dtype=dtype, device=device)).abs().max() < 1e-10
    assert (K.sum(0).abs() < 1e-10).all() and (K[:, 0] - w / w.norm()).abs().max() < 1e-10
    return K


def mat_k(seed, key, k, device="cpu"):
    """(o, C, w, f): o permutation of k, C k x k, w zero-sum with w^T C = e_f."""
    r = np.random.default_rng([seed, key, 314159])
    o = r.permutation(k)
    w = r.normal(size=k)
    w = w - w.mean()
    w = w / np.linalg.norm(w) * r.uniform(1.3, 1.9)
    f = int(r.integers(k))
    G = r.normal(size=(k, k))
    Pw = np.eye(k) - np.outer(w, w) / (w @ w)
    C = Pw @ G
    C[:, f] = C[:, f] + w / (w @ w)
    # positive shared-mean weights (locked-style consensus mean):
    # mean = sum_r mw_r h_r with mw_r > 0, sum(mw) ~ U(1.2, 1.8)
    rw = r.uniform(0.5, 1.5, size=k)
    rw = rw / rw.sum() * r.uniform(1.2, 1.8)
    C = C + np.outer(np.ones(k), rw - C.sum(0) / k)  # w^T 1 = 0 -> w^T C unchanged
    wc = w @ C
    assert abs(wc[f] - 1) < 1e-9 and abs(np.abs(wc).sum() - 1) < 1e-8 and abs(w.sum()) < 1e-12
    assert np.abs(C.sum(0) / k - rw).max() < 1e-12 and (rw > 0).all()
    return (
        T.tensor(o, device=device),
        T.tensor(C, dtype=T.float32, device=device),
        T.tensor(w, dtype=T.float64, device=device),
        f,
    )


def far_groups(sim, g, order):
    """Partition range(n) into groups of size g (greedy far grouping)."""
    n = sim.shape[0]
    gid = -np.ones(n, dtype=np.int64)
    free = np.ones(n, dtype=bool)
    gidn = 0
    for i in order:
        if not free[i]:
            continue
        cand = np.flatnonzero(free)
        cand = cand[cand != i]
        pick = cand[np.argsort(sim[i, cand])[: g - 1]]
        gid[i] = gidn
        gid[pick] = gidn
        free[i] = False
        free[pick] = False
        gidn += 1
    assert (gid >= 0).all() and gidn == n // g
    return gid


def group_slots(gid, k, key):
    """content (n, k-1) ints (content[:,0] = self), sign (n, k-1) in {+-1} (sign[:,0]=1)."""
    n = gid.shape[0]
    r = k - 1
    content = np.zeros((n, r), dtype=np.int64)
    sign = np.ones((n, r))
    rng = np.random.default_rng([key, 99173])
    for g in np.unique(gid):
        mem = np.flatnonzero(gid == g)
        for i in mem:
            content[i, 0] = i
            content[i, 1:] = [m for m in mem if m != i]
            sign[i, 1:] = rng.choice([-1.0, 1.0], size=r - 1)
    return content, sign


def wire_k(X, mi, seed, key, rot, k, gen=None, locked_mat=False):
    """X: (k, 32, C, H, W). Returns q (k, 32, C, H, W), ctx, R."""
    kk = seed * 100000000 + key
    dev = X.device
    R = p.rotation(kk) if rot else None
    if rot:
        X = T.cat([p.turn(R, X[0])[None], X[1:]], 0)
    o, C, w, f = p.mat(mi, key) if locked_mat else mat_k(mi, key, k, dev)
    with T.no_grad():
        feats = F.normalize(X[0].flatten(1).double(), dim=1)
        order = np.random.default_rng([seed, key, 713]).permutation(32)
        gid = far_groups((feats @ feats.T).cpu().numpy(), k - 1, order)
        content, sign = group_slots(gid, k, key)
    Qbase = p.mix(C, X.index_select(0, o))
    mean = Qbase.double().flatten(2).mean(0)  # (32, D)
    gm = mean.clone()
    for g in np.unique(gid):
        mem = T.as_tensor(np.flatnonzero(gid == g), device=dev)
        gm[mem] = mean[mem].mean(0)
    d = w.double().norm()
    K = zero_sum_basis(k, w.double(), seed=kk + 733, device=dev)  # (k, k-1)
    gq = T.randn(
        32,
        k - 1,
        k - 1,
        generator=T.Generator(device=dev).manual_seed(kk + 501),
        dtype=T.float64,
        device=dev,
    )
    Qr, _ = T.linalg.qr(gq)  # per-row random orthogonal
    U = T.einsum("sr,irj->isj", K, Qr)  # U[i, s, r]
    X0 = X[0].double().flatten(1)
    cont = T.as_tensor(content, device=dev)
    sg = T.as_tensor(sign, dtype=T.float64, device=dev)
    Xc = X0[cont] * sg[:, :, None]  # (32, k-1, D)
    Q = gm[:, None, :] + T.einsum("isr,ird->isd", U, Xc) / d  # (32, k, D)
    Q = Q.permute(1, 0, 2).contiguous()  # (k, 32, D)
    ctx = dict(U=U, d=d, content=content, sign=sign, k=k, gid=gid)
    return Q.float().reshape(k, 32, *X.shape[2:]), ctx, R


def dual_k(Y, ctx):
    """Y: (k, 32, ...) -> z: (32, ...)."""
    U, d, k = ctx["U"], ctx["d"], ctx["k"]
    r = k - 1
    dev = Y.device
    Yf = Y.double().flatten(2)
    proj = T.einsum("isr,sid->ird", U, Yf)  # (32, r, D)
    cont = T.as_tensor(ctx["content"], device=dev).reshape(-1)
    sg = T.as_tensor(ctx["sign"], dtype=T.float64, device=dev).reshape(-1)
    z = T.zeros(32, Yf.shape[2], dtype=T.float64, device=dev)
    z.index_add_(0, cont, proj.reshape(-1, Yf.shape[2]) * sg[:, None])
    z = z * (d / r)
    return z.float().reshape(32, *Y.shape[2:])


def encode_k(H, ctx):
    """H: (32, ...) gradient wrt z -> P: (k, 32, ...) zero-sum over streams."""
    U, d, k = ctx["U"], ctx["d"], ctx["k"]
    r = k - 1
    dev = H.device
    Hf = H.double().flatten(1)
    cont = T.as_tensor(ctx["content"], device=dev)
    sg = T.as_tensor(ctx["sign"], dtype=T.float64, device=dev)
    Hc = Hf[cont] * sg[:, :, None]  # (32, r, D)
    P = T.einsum("isr,ird->sid", U, Hc) * (d / r)  # (k, 32, D)
    P = P.reshape(k, 32, *H.shape[1:])
    return p.exact(P.float())
