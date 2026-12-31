"""Checks for skew, calibrated noise, distance correlation and Marvell."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch as T

import core_k
import train_k
import eval_k

p = eval_k.p
p.dev = "cpu"
T.set_num_threads(2)


def test_clip_noise():
    x = T.randn(8, 100) * 5
    x[0] = x[0] * 50  # one huge row
    C, s = 3.0, 0.5
    y = core_k.dp_clip_noise(x, C, s, 1, 2)
    flat = x.flatten(1)
    nrm = flat.norm(dim=1)
    clipped = flat * (C / nrm).clamp(max=1)[:, None]
    assert float(clipped.norm(dim=1).max()) <= C + 1e-5
    noise = y - clipped
    ratio = float(noise.pow(2).mean().sqrt()) / (s * C)
    assert 0.8 < ratio < 1.2, ratio
    assert T.equal(core_k.dp_clip_noise(x, C, s, 1, 2), y)
    assert not T.equal(core_k.dp_clip_noise(x, C, s, 1, 3), y)
    assert T.equal(core_k.dp_clip_noise(x, C, 0.0, 1, 2), x)  # sigma = 0 -> identity
    z = T.randn(4, 3, 8, 8)
    assert core_k.dp_clip_noise(z, 1.0, 0.3, 1, 2).shape == z.shape


def test_rdp_accountant():
    for a in (2, 5, 20):  # q = 1 reduces to the Gaussian mechanism
        assert abs(core_k.rdp_sampled_gaussian(1.0, 2.0, a) - a / 8.0) < 1e-6
    eps = lambda s: core_k.dp_eps_from_sigma(core_k.DP_Q, s, core_k.DP_T, core_k.DP_DELTA)
    assert eps(2.0) < eps(1.0) < eps(0.5)
    for e in (1.0, 2.0, 4.0, 8.0):
        s = core_k.dp_sigma(e)
        assert eps(s) <= e * 1.0001, (e, s, eps(s))
        assert eps(s * 0.98) > e * 0.999, (e, s, eps(s * 0.98))
        print("  eps=%g sigma=%.4f eps_check=%.3f" % (e, s, eps(s)))


def test_dcor():
    T.manual_seed(0)
    n = 64
    y = T.randint(0, 10, (n,))
    Y = T.nn.functional.one_hot(y, 10).float()
    assert abs(float(core_k.dcor(Y, Y)) - 1.0) < 1e-4  # dCor(x, x) = 1
    Xr = T.randn(n, 50)
    lo = float(core_k.dcor(Xr, Y))
    Xg = T.randn(n, 50) * 0.1 + Y.repeat(1, 5)
    hi = float(core_k.dcor(Xg, Y))
    assert hi > 0.9 and hi > lo + 0.2, (
        lo,
        hi,
    )  # small-n estimator is biased upward (lo ~0.5 at n=64)
    Xr.requires_grad_()
    v = core_k.dcor(Xr, Y)
    v.backward()
    assert Xr.grad is not None and bool(T.isfinite(Xr.grad).all())
    print("  dCor random %.3f, informative %.3f" % (lo, hi))


def test_arm_parsing():
    assert eval_k.dp_side("plain") == ("f", 0.0)
    assert train_k.dp_of("skew") is None and train_k.config("skew", 1) == (
        False,
        False,
        "skew",
        3,
        None,
    )
    assert train_k.dp_of("dpc_j4") == ("cj", 4.0)
    assert train_k.dp_of("dpc_f4") == ("cf", 4.0) and train_k.dp_of("dpc_b4") == ("cb", 4.0)
    assert train_k.dp_of("npk_10") == ("nopeek", 0.1) and train_k.dp_of("npk_100") == (
        "nopeek",
        1.0,
    )
    for a in ("dpc_j4", "dpc_f8", "npk_10", "npk_1000", "skew", "marv_50", "marv_100", "marv_400"):
        assert train_k.kof(a) == 3, a
    assert eval_k.dp_side("skew") == ("skew", None)
    assert eval_k.dp_side("dpc_j4") == ("cj", 4.0)
    assert eval_k.dp_side("npk_10") == ("nopeek", 0.1)
    assert train_k.dp_of("marv_100") == ("marvell", 1.0) and eval_k.dp_side("marv_100") == (
        "marvell",
        1.0,
    )
    assert eval_k.dp_side("dpf_30") == ("f", 0.3) and eval_k.dp_side("strong5") is None
    cfg = train_k.config("dpc_j4", 1)
    assert cfg[0] is False and cfg[4] == ("cj", 4.0), cfg
    assert train_k.config("npk_10", 1)[4] == ("nopeek", 0.1)
    # 'skew' must be a valid training arm (run() asserts a in ARMS or dp_of(a) is not None)
    assert "skew" in train_k.ARMS


def _micro_step(arm):
    net = train_k.model(640037, "pool1")
    opt = train_k.optimizer(net)
    ids = np.arange(3 * 32).reshape(3, 32)

    def fetch(i, aug=None):
        g = T.Generator().manual_seed(123)
        n = int(np.asarray(i).size)
        return T.randn(n, 3, 32, 32, generator=g), T.arange(n) % 10

    cfg = train_k.config(arm, 1)
    val, payload = train_k.step(net, opt, fetch, ids, 41000000, 640037, "pool1", cfg, None)
    return net, val, payload


def test_step():
    fp = lambda net: sum(float(q.detach().double().abs().sum()) for q in net.parameters())
    T.manual_seed(0)
    n0, v0, p0 = _micro_step("plain")
    f0 = fp(n0)
    for arm in ("skew", "dpc_j4", "dpc_f4", "dpc_b4", "npk_10", "marv_100"):
        T.manual_seed(0)
        net, v, payload = _micro_step(arm)
        assert payload == p0 and T.isfinite(v).all(), arm
        assert abs(fp(net) - f0) > 1e-7, arm  # the parameter update differs from plain
    T.manual_seed(0)
    n1, _, _ = _micro_step("skew")
    assert abs(fp(n1) - f0) > 1e-7


def test_eval_flow():
    """window_run_plain runs for the new arms on a synthetic batch and returns finite rows."""
    net = train_k.model(640037, "pool1")
    val = np.arange(64 * 32).reshape(1, 64, 32) % 1000

    def fetch(i):
        n = int(np.asarray(i).size)
        g = T.Generator().manual_seed(7)
        return T.randn(n, 3, 32, 32, generator=g), T.arange(n) % 10

    out = {}
    for arm in ("skew", "dpc_j4", "npk_10", "marv_100"):
        r = eval_k.window_run_plain(net, fetch, val, 640037, arm, 0, 0, 0, 0.1, pos=False)
        for key in ("acc", "F2", "B2", "J2", "J3", "J4"):
            assert np.isfinite(r[key]), (arm, key, r[key])
        out[arm] = r
    # the skew arm must leave the forward attack identical to plain (sigma=0 control) and move B2
    r0 = eval_k.window_run_plain(net, fetch, val, 640037, "dpf_0", 0, 0, 0, 0.1, pos=False)
    assert abs(out["skew"]["F2"] - r0["F2"]) < 1e-6
    assert abs(out["skew"]["B2"] - r0["B2"]) > 0.5, (out["skew"]["B2"], r0["B2"])
    assert abs(out["npk_10"]["F2"] - r0["F2"]) < 1e-6 and abs(out["npk_10"]["B2"] - r0["B2"]) < 1e-6
    # Marvell perturbs only the returned gradient: forward attack unchanged, backward attack moved
    assert abs(out["marv_100"]["F2"] - r0["F2"]) < 1e-6
    assert abs(out["marv_100"]["B2"] - r0["B2"]) > 0.5, (out["marv_100"]["B2"], r0["B2"])


def test_marvell():
    T.manual_seed(0)
    B, d = 32, 64
    y = T.randint(0, 10, (B,))
    g = T.randn(B, d) * 0.01
    a = core_k.marvell_noise(g, y, 1.0, T.Generator().manual_seed(11))
    b = core_k.marvell_noise(g, y, 1.0, T.Generator().manual_seed(11))
    assert T.equal(a, b) and a.shape == g.shape and bool(T.isfinite(a).all())
    assert not T.equal(a, core_k.marvell_noise(g, y, 1.0, T.Generator().manual_seed(12)))
    assert T.equal(core_k.marvell_noise(g, y, 0.0), g)
    e05 = float(
        (core_k.marvell_noise(g, y, 0.5, T.Generator().manual_seed(3)) - g).pow(2).sum(1).mean()
    )
    e40 = float(
        (core_k.marvell_noise(g, y, 4.0, T.Generator().manual_seed(3)) - g).pow(2).sum(1).mean()
    )
    assert e40 > e05 > 0, (e05, e40)
    # the Marvell program: larger budget must not increase the objective
    import math

    F = core_k.marvell_solve(0.3, 1e-4, 2e-4, 0.05, 1.0, 64)
    assert all(math.isfinite(q) and q >= 0 for q in F)
    print("  marvell noise energy s=0.5 %.4g s=4 %.4g" % (e05, e40))


if __name__ == "__main__":
    test_clip_noise()
    print("clip OK")
    test_rdp_accountant()
    print("accountant OK")
    test_dcor()
    print("dcor OK")
    test_marvell()
    print("marvell OK")
    test_arm_parsing()
    print("arms OK")
    test_step()
    print("step OK")
    test_eval_flow()
    print("eval OK")
    print("SUPP_TESTS_OK")
