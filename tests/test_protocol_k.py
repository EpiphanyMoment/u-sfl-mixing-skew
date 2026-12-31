"""Local smoke tests for the k-stream protocol (identity-server decode, adjoint, invariants)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import torch as T
import protocol as p
import protocol_k as pk

T.manual_seed(0)
p.dev = "cpu"


def check(k, rot, seed=640037, key=42001000, mi=473101):
    X = T.relu(T.randn(k, 32, 128, 8, 8, dtype=T.float32))  # ReLU-like nonnegative features
    q, ctx, R = pk.wire_k(X, mi, seed, key, rot, k)
    assert q.shape == X.shape and q.dtype == T.float32
    # determinism
    q2, _, _ = pk.wire_k(X, mi, seed, key, rot, k)
    assert T.equal(q, q2)
    # axes: orthonormal per row, zero-sum over streams
    U = ctx["U"]
    G = T.einsum("isr,ist->irt", U, U)
    assert (G - T.eye(k - 1, dtype=T.float64)).abs().max() < 1e-10, (G - T.eye(k - 1)).abs().max()
    assert U.sum(1).abs().max() < 1e-10
    # content: each target appears exactly k-1 times
    cont = T.as_tensor(ctx["content"])
    cnt = T.bincount(cont.reshape(-1), minlength=32)
    assert (cnt == k - 1).all()
    assert (cont[:, 0] == T.arange(32)).all()
    # identity server: Y = q -> z = X[0] (or turn(R, X[0]))
    z = pk.dual_k(q, ctx)
    ref = p.turn(R, X[0]) if rot else X[0]
    err = (z.double() - ref.double()).norm() / ref.double().norm()
    # adjoint: <dual(delta), H> == <delta, encode(H)>
    delta = T.randn(k, 32, 128, 8, 8, dtype=T.float64)
    H = T.randn(32, 128, 8, 8, dtype=T.float64)
    lhs = (pk.dual_k(delta, ctx).double() * H).sum()
    P = pk.encode_k(H, ctx)
    rhs = (delta * P.double()).sum()
    assert P.shape == (k, 32, 128, 8, 8) and (P.double().sum(0) == 0).all()
    rel = abs(lhs - rhs) / abs(lhs)
    # encode on zero-sum input is the same as on the zero-sum part
    print(
        f"k={k} rot={rot}: decode relerr={err:.2e}  adjoint relerr={rel:.2e}  |z-ref|/|ref|={err:.2e}  "
        f"P norm={P.norm():.3f}"
    )
    assert err < 1e-4 and rel < 1e-6
    return err


if __name__ == "__main__":
    import core_k

    core_k.init("cpu")
    g = T.randn(32, 1024, dtype=T.float64)
    s = p.skew(g, 640037, 42001000)
    h = 0.25 * g + (3**0.5 / 4) * s
    assert abs(float((g * s).sum())) < 1e-9
    T.testing.assert_close(h.norm(), 0.5 * g.norm())
    T.testing.assert_close(
        T.nn.functional.cosine_similarity(h.flatten(), g.flatten(), dim=0), g.new_tensor(0.5)
    )
    for k in (3, 5, 9):
        for rot in (False, True):
            check(k, rot)
    print("ALL OK")
