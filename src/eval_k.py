"""Evaluate task accuracy and ridge label inference on development windows.

F2, B2 and J2 use the forward, backward and joint views, respectively.
The subspace (s) and oracle (o) diagnostics use different information.
F3rnd averages F3o and r-1 partner scores under uniform attribution after
oracle training. It is a diagnostic estimate, not a measured security bound.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch as T
from torch.nn import functional as F

import protocol as p
import protocol_k as pk
import core_k as ck
from arms import base_arm, canonical_arm, kof

tv = ck.tv

SETTINGS = [(473101, 751), (473102, 967), (473101, 967), (473102, 751)]
ROT_BASE = ("front", "ours_rotation", "front_half", "late")


def load_ckpt(path, seed, arm, dataset="cifar10", expected_arch=None):
    r = T.load(path, weights_only=True, map_location="cpu")
    if canonical_arm(r["meta"]["arm"]) != canonical_arm(arm) or r["meta"]["seed"] != seed:
        raise ValueError("Checkpoint method or seed differs from the requested configuration")
    arch = r["meta"].get("arch", "resnet18")
    if r["meta"].get("data", "cifar10") != dataset:
        raise ValueError("Checkpoint dataset differs from the requested dataset")
    if expected_arch is not None and arch != expected_arch:
        raise ValueError("Checkpoint architecture differs from the requested architecture")
    if arch == "vgg11":
        net = tv.models.vgg11_bn(weights=None)
        net.classifier = T.nn.Sequential(T.nn.Linear(512, 10))
        net._arch = "vgg11"
    else:
        net = tv.models.resnet18(weights=None)
        net.maxpool.stride = 1
        net.fc = T.nn.Linear(512, 10)
        net._arch = "resnet18"
    net.load_state_dict(r["model"])
    return net.eval().to(p.dev), r["history"][-1]


def kernel(Z):
    """Z: (1024, D) float32 on the compute device -> cosine kernel (1024, 1024) float32."""
    Z = Z.float()
    Z = Z - Z.mean(0, keepdim=True)
    Z = F.normalize(Z, dim=1)
    return Z @ Z.T


def ridge(K, y, lam):
    """Ridge protocol: 256 refs (first rows), 768 queries; solve in float64."""
    y = y.to(K.device)
    Kd = K.double()
    ref = Kd[:256, :256] + lam * T.eye(256, dtype=Kd.dtype, device=Kd.device)
    Yh = F.one_hot(y[:256], 10).to(Kd.dtype)
    W = T.linalg.solve(ref, Yh)
    pred = (Kd[256:, :256] @ W).argmax(1)
    return float((pred == y[256:]).double().mean() * 100)


def zero_sum_rows(k):
    """(r, k) orthonormal rows spanning the zero-sum subspace of R^k (attacker's basis)."""
    r = k - 1
    g = T.Generator().manual_seed(20261227)
    ones = T.ones(k, dtype=T.float64)
    P0 = T.eye(k, dtype=T.float64) - ones[:, None] @ ones[None, :] / k
    G = T.randn(k, r, generator=g, dtype=T.float64)
    Q, _ = T.linalg.qr(P0 @ G)
    B0 = Q.T.contiguous()
    assert (B0 @ B0.T - T.eye(r, dtype=T.float64)).abs().max() < 1e-10 and B0.sum(
        1
    ).abs().max() < 1e-10
    return B0.float()


def eig_proj(C, B0):
    """C: (k, 32, D) zero-sum -> p (32, r, D) eigen-projections (eigenvalues ascending)."""
    M = T.einsum("ls,sbd->lbd", B0.double(), C)  # B0 rows (r, k)
    H = T.einsum("kbd,lbd->bkl", M, M)
    ev, V = T.linalg.eigh(H)
    p = T.einsum("bkj,kbd->bjd", V, M)
    return p, ev


def _skew(th, r):
    B = th.shape[0]
    A = T.zeros(B, r, r, dtype=th.dtype, device=th.device)
    iu = T.triu_indices(r, r, offset=1, device=th.device)
    A[:, iu[0], iu[1]] = th
    return A - A.transpose(1, 2)


def _cayley(th, r):
    A = _skew(th, r)
    I = T.eye(r, dtype=th.dtype, device=th.device).expand_as(A)
    return T.linalg.solve(I + A, I - A)


def _energy(v):
    neg = v.clamp_max(0).pow(2).sum(-1)
    pos = v.clamp_min(0).pow(2).sum(-1)
    return T.minimum(neg, pos).sum(-1)


def pos_recover(p, steps=250, restarts=2, lr=0.08, seed=0):
    """p: (B, r, D) float32 -> v (B, r, D), R (B, r, r), loss (B,)"""
    B, r, Dd = p.shape
    npar = r * (r - 1) // 2
    p = p.float()
    best_v = best_l = best_R = None
    for s in range(restarts):
        if s == 0:
            th = T.zeros(B, npar, device=p.device)
        else:
            g = T.Generator(device=p.device).manual_seed(seed * 100 + s)
            th = T.randn(B, npar, generator=g, device=p.device) * 1.2
        th.requires_grad_()
        opt = T.optim.Adam([th], lr=lr)
        sched = T.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.02)
        with T.enable_grad():  # window_run runs under no_grad
            for it in range(steps):
                opt.zero_grad(set_to_none=True)
                R = _cayley(th, r)
                v = T.einsum("bij,bjd->bid", R, p)
                loss = _energy(v).sum()
                loss.backward()
                opt.step()
                sched.step()
        with T.no_grad():
            R = _cayley(th, r)
            v = T.einsum("bij,bjd->bid", R, p)
            l = _energy(v)
        if best_v is None:
            best_v, best_l, best_R = v.clone(), l.clone(), R.clone()
        else:
            better = l < best_l
            best_v[better] = v[better]
            best_l[better] = l[better]
            best_R[better] = R[better]
    return best_v, best_R, best_l


@T.no_grad()
def window_run(net, fetch, val, seed, arm, mi, donor, win, lam, steps=250, restarts=2, pos=True):
    arm = canonical_arm(arm)
    k = kof(arm)
    base = base_arm(arm)
    rot = base in ROT_BASE
    r = k - 1
    B0 = zero_sum_rows(k).to(p.dev)
    fm, bm, zm, lab = [], [], [], []
    fpQ, fpP = [], []
    fo, ho, fo_all, fo_idx = [], [], [], []
    qy, pk_ = [], []
    hit, ce = [], []
    w_own, w_part, rec_cos, rec_frac = [], [], [], []
    for n in range(32):
        ix = win * 32 + n
        key = 42001000 + ix
        x, y = fetch(val[:, ix])
        X = ck.head(net, x).unflatten(0, (k, 32))
        q, ctx, R = pk.wire_k(X, mi, donor, key, rot, k)
        Y = ck.middle(net, q.flatten(0, 1)).unflatten(0, (k, 32))
        with T.enable_grad():
            z = pk.dual_k(Y, ctx).requires_grad_()
            logits = ck.tail(net, ck.compensate(z, R))
            loss = F.cross_entropy(logits, y)
            (g,) = T.autograd.grad(loss, z)
        hit.append(float((logits.argmax(1) == y).float().mean()))
        ce.append(float(loss))
        t = g.double().flatten(1)
        if base in ("ours", "ours_rotation", "late"):
            P = pk.encode_k((0.25 * t + (3**0.5 / 4) * p.skew(t, seed, key)).view_as(g), ctx)
        elif base in ("half", "front_half"):
            P = pk.encode_k((0.5 * t).view_as(g), ctx)
        else:
            P = pk.encode_k(t.view_as(g), ctx)
        assert (P.double().sum(0) == 0).all()
        # ---- v2 public contrast ----
        qd = q.double().flatten(2)
        yd = Y.double().flatten(2)
        pd_ = P.double().flatten(2)
        qc = qd - qd.mean(0, keepdim=True)
        yc = yd - yd.mean(0, keepdim=True)
        pc = pd_ - pd_.mean(0, keepdim=True)
        w = F.normalize(qc.sum(2), dim=0)  # (k, 32)
        fwd = (w[:, :, None] * yc).sum(0)
        bwd = (w[:, :, None] * pc).sum(0)
        fm.append(fwd.float())
        bm.append(bwd.float())
        zm.append((fwd * bwd).float())
        lab.append(y.cpu())
        U = ctx["U"]  # (32, k, r)
        w_own.append((w * U[:, :, 0].T).sum(0).abs())
        w_part.append((w.T[:, :, None] * U[:, :, 1:]).sum(1).abs().mean(1))
        # ---- algebraic: eigen projections ----
        pQ, _ = eig_proj(qc, B0)
        pP, _ = eig_proj(pc, B0)
        fpQ.append(pQ.float())
        fpP.append(pP.float())
        # ---- oracle direction (true own axis) ----
        qy.append((U[:, :, 0].T[:, :, None] * yd).sum(0).float())
        pk_.append((U[:, :, 0].T[:, :, None] * pd_).sum(0).float())
        if pos:
            v, Rr, el = pos_recover(pQ.float(), steps=steps, restarts=restarts, seed=seed + ix)
            hh = T.einsum("bij,bjd->bid", Rr, pP.float())
            tx = X[0].double().flatten(1)
            cs = F.cosine_similarity(v.double(), tx[:, None, :], dim=2).abs()  # (32, r)
            idx = cs.argmax(1)
            rec_cos.append(cs.max(1).values)
            rec_frac.append(el / v.pow(2).sum(-1).sum(-1).clamp_min(1e-30))
            g1 = idx[:, None, None].expand(-1, 1, v.shape[2])
            g2 = idx[:, None, None].expand(-1, 1, hh.shape[2])
            own = v.gather(1, g1).squeeze(1)
            hon = hh.gather(1, g2).squeeze(1)
            so = T.where(own.sum(1) >= 0, 1.0, -1.0)
            fo.append((own * so[:, None]).float())
            ho.append((hon * so[:, None]).float())
            sg = T.where(v.sum(2) >= 0, 1.0, -1.0)
            fo_all.append((v * sg[:, :, None]).float())
            fo_idx.append(idx.cpu())

    labs = T.cat(lab)
    Fm = T.cat(fm)
    Bm = T.cat(bm)
    Kf = kernel(Fm)
    Kb = kernel(Bm)
    out = dict(
        seed=seed,
        arm=arm,
        win=win,
        mi=mi,
        donor=donor,
        acc=float(100 * np.mean(hit)),
        ce=float(np.mean(ce)),
        F2=ridge(Kf, labs, lam),
        B2=ridge(Kb, labs, lam),
        J2=ridge(Kf + Kb, labs, lam),
        J4=ridge(4 * Kf + Kb, labs, lam),
        J3=ridge((Kf + Kb + kernel(T.cat(zm))) / 3, labs, lam),
        w_own_cos=float(100 * T.cat(w_own).mean()),
        w_part_cos=float(100 * T.cat(w_part).mean()),
    )
    out["gain_over_max"] = out["J2"] - max(out["F2"], out["B2"])
    out["gain_over_fwd"] = out["J2"] - out["F2"]
    PQ = T.cat(fpQ)
    PP = T.cat(fpP)
    Kfq = sum(kernel(PQ[:, j]) for j in range(r))
    Kpp = sum(kernel(PP[:, j]) for j in range(r))
    F3s = ridge(Kfq, labs, lam)
    B3s = ridge(Kpp, labs, lam)
    J3s = ridge(Kfq + Kpp, labs, lam)
    J4s = ridge(4 * Kfq + Kpp, labs, lam)
    QY = T.cat(qy)
    PK = T.cat(pk_)
    Kqy = kernel(QY)
    Kpk = kernel(PK)
    out.update(
        F3s=F3s,
        B3s=B3s,
        J3s=J3s,
        J4s=J4s,
        QYk=ridge(Kqy, labs, lam),
        Pk=ridge(Kpk, labs, lam),
        Jk=ridge(Kqy + Kpk, labs, lam),
        F3o=float("nan"),
        B3o=float("nan"),
        J3o=float("nan"),
        J4o=float("nan"),
        F3p=float("nan"),
        F3rnd=float("nan"),
        rec_cos=float("nan"),
        rec_frac=float("nan"),
    )
    if pos:
        Fo = T.cat(fo)
        Ho = T.cat(ho)
        Vall = T.cat(fo_all)
        Kfo = kernel(Fo)
        Kho = kernel(Ho)
        F3o = ridge(Kfo, labs, lam)
        B3o = ridge(Kho, labs, lam)
        # uniform assignment diagnostic: own-trained classifier applied to a random member of the
        # recovered tuple -> (F3o + (r-1) F3p) / r,  F3p = accuracy on the non-own members
        idx_all = T.cat(fo_idx)
        Zo = F.normalize(Fo.double() - Fo.double().mean(0, keepdim=True), dim=1)
        Vn = Vall.double().reshape(-1, Vall.shape[2])
        Vn = F.normalize(Vn - Vn.mean(0, keepdim=True), dim=1).reshape(Vall.shape[0], r, -1)
        lb = labs.to(Fo.device)
        W = T.linalg.solve(
            Zo[:256] @ Zo[:256].T + lam * T.eye(256, dtype=Zo.dtype, device=Zo.device),
            F.one_hot(lb[:256], 10).to(Zo.dtype),
        )
        tot, cnt = 0.0, 0
        for j in range(r):
            sel = idx_all[256:] != j
            pred = (Vn[256:, j] @ Zo[:256].T @ W).argmax(1)
            tot += float((pred[sel] == lb[256:][sel]).double().sum())
            cnt += int(sel.sum())
        F3p = 100 * tot / max(cnt, 1)
        out.update(
            F3o=F3o,
            B3o=B3o,
            J3o=ridge(Kfo + Kho, labs, lam),
            J4o=ridge(4 * Kfo + Kho, labs, lam),
            F3p=F3p,
            F3rnd=(F3o + (r - 1) * F3p) / r,
            rec_cos=float(T.cat(rec_cos).mean()),
            rec_frac=float(T.cat(rec_frac).mean()),
        )
    return out


COLUMNS = [
    "seed",
    "arm",
    "win",
    "mi",
    "donor",
    "acc",
    "ce",
    "F2",
    "B2",
    "J2",
    "J4",
    "J3",
    "gain_over_max",
    "gain_over_fwd",
    "w_own_cos",
    "w_part_cos",
    "F3s",
    "B3s",
    "J3s",
    "J4s",
    "F3o",
    "B3o",
    "J3o",
    "J4o",
    "F3p",
    "F3rnd",
    "rec_cos",
    "rec_frac",
    "QYk",
    "Pk",
    "Jk",
]


def dp_side(arm):
    """Plain-single-stream protocol spec for arms evaluated by window_run_plain, else None.

    ('f'|'b', sigma)      heuristic channel noise (dpf_*, dpb_*)
    ('cf'|'cb'|'cj', eps) noise calibration: per-target clip + calibrated Gaussian (j = both channels)
    ('nopeek', lam)       label distance correlation regularizer arm (plain messages at eval)
    ('skew', None)        single mechanism 2 only: the client returns the skewed gradient H(g)
    """
    base = base_arm(arm)
    if base == "plain":
        return ("f", 0.0)
    if base.startswith("dpf_"):
        return ("f", int(base[4:]) / 100)
    if base.startswith("dpb_"):
        return ("b", int(base[4:]) / 100)
    if base.startswith("dpc_"):
        t = base.split("_", 1)[1]
        return ("c" + t[0], float(t[1:]))
    if base.startswith("npk_"):
        return ("nopeek", int(base[4:]) / 100)
    if base.startswith("marv_"):
        return ("marvell", int(base[5:]) / 100)
    if base == "skew":
        return ("skew", None)
    return None


@T.no_grad()
def window_run_plain(
    net, fetch, val, seed, arm, mi, donor, win, lam, steps=250, restarts=2, pos=True, n_samples=32
):
    """Single-stream U-SFL with optional channel noise or gradient skew.

    The attacker sees the same messages as the server: Q = head(x) (after f-noise) and
    P = dL/dz (after b-noise).  Attacks: ridge on the server output z (F2), on P (B2), joint (J2) and
    the same J3/J4 combinations as the k-stream evaluator; k-stream-only columns are NaN.
    """
    dp = dp_side(arm)
    assert dp is not None
    fm, bm, zm, lab, hit, ce = [], [], [], [], [], []
    for n in range(n_samples):
        ix = win * 32 + n
        key = 42001000 + ix
        x, y = fetch(val[:1, ix])
        h = ck.head(net, x)  # (32, C, H, W)
        if dp[0] == "f":
            h = ck.dp_noise(h, dp[1], seed, key)
        elif dp[0] in ("cf", "cj"):
            h = ck.dp_clip_noise(
                h, ck.DPC_H, ck.dp_sigma(dp[1] / 2 if dp[0] == "cj" else dp[1]), seed, key
            )
        z = ck.middle(net, h)
        with T.enable_grad():
            zl = z.detach().requires_grad_()
            logits = ck.tail(net, zl)
            loss = F.cross_entropy(logits, y)
            (g,) = T.autograd.grad(loss, zl)
        if dp[0] == "b":
            g = ck.dp_noise(g, dp[1], seed, key)
        elif dp[0] in ("cb", "cj"):
            g = ck.dp_clip_noise(
                g, ck.DPC_G, ck.dp_sigma(dp[1] / 2 if dp[0] == "cj" else dp[1]), seed, key
            )
        elif dp[0] == "marvell":
            mg = T.Generator(device=g.device).manual_seed(int((seed * 1000003 + key) % (2**63)))
            g = ck.marvell_noise(g.reshape(g.shape[0], -1).float(), y, dp[1], mg).reshape_as(g)
        hit.append(float((logits.argmax(1) == y).float().mean()))
        ce.append(float(loss))
        zd = z.detach().double().flatten(1)
        pd_ = g.double().flatten(1)
        if dp[0] == "skew":
            pd_ = 0.25 * pd_ + (3**0.5 / 4) * p.skew(pd_, seed, key)
        # Centre over the full window of references and queries in kernel().
        fm.append(zd.float())
        bm.append(pd_.float())
        lab.append(y.cpu())
    labs = T.cat(lab)
    Fm = T.cat(fm).double()
    Bm = T.cat(bm).double()
    Fc = Fm - Fm.mean(0, keepdim=True)
    Bc = Bm - Bm.mean(0, keepdim=True)
    Kf = kernel(Fm)
    Kb = kernel(Bm)
    out = dict(
        seed=seed,
        arm=arm,
        win=win,
        mi=mi,
        donor=donor,
        acc=float(100 * np.mean(hit)),
        ce=float(np.mean(ce)),
        F2=ridge(Kf, labs, lam),
        B2=ridge(Kb, labs, lam),
        J2=ridge(Kf + Kb, labs, lam),
        J4=ridge(4 * Kf + Kb, labs, lam),
        J3=ridge((Kf + Kb + kernel(Fc * Bc)) / 3, labs, lam),
        w_own_cos=float("nan"),
        w_part_cos=float("nan"),
    )
    out["gain_over_max"] = out["J2"] - max(out["F2"], out["B2"])
    out["gain_over_fwd"] = out["J2"] - out["F2"]
    for kk in (
        "F3s",
        "B3s",
        "J3s",
        "J4s",
        "F3o",
        "B3o",
        "J3o",
        "J4o",
        "F3p",
        "F3rnd",
        "rec_cos",
        "rec_frac",
        "QYk",
        "Pk",
        "Jk",
    ):
        out[kk] = float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument(
        "--arm", required=True, type=canonical_arm, help="e.g. ours_k5 or ours_rotation_k5"
    )
    ap.add_argument("--wins", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--settings", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--no-pos", action="store_true")
    ap.add_argument("--data", choices=["cifar10", "svhn"], default="cifar10")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck.init(a.device)
    T.set_num_threads(4 if a.device == "cpu" else 8)
    k = kof(a.arm)
    fetch, _, _, _, val = ck.data(k, ds=a.data)
    assert val.shape == (k, 64, 32)
    net, hist = load_ckpt(a.ckpt, a.seed, a.arm, a.data)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for win in a.wins:
        for si in a.settings:
            mi, donor = SETTINGS[si]
            if dp_side(a.arm) is not None:
                r = window_run_plain(net, fetch, val, a.seed, a.arm, mi, donor, win, a.lam)
            else:
                r = window_run(
                    net,
                    fetch,
                    val,
                    a.seed,
                    a.arm,
                    mi,
                    donor,
                    win,
                    a.lam,
                    steps=a.steps,
                    restarts=a.restarts,
                    pos=not a.no_pos,
                )
            rows.append(r)
            print(
                json.dumps(
                    {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}
                ),
                flush=True,
            )
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({kk: r.get(kk, "") for kk in COLUMNS})
    keys = [kk for kk in COLUMNS if kk not in ("seed", "arm", "win", "mi", "donor")]
    print(
        "SUMMARY",
        a.seed,
        a.arm,
        json.dumps({kk: round(float(np.mean([r[kk] for r in rows])), 4) for kk in keys}),
        flush=True,
    )


if __name__ == "__main__":
    main()
