"""Simulate training with 3, 5 or 9 streams and single-stream baselines."""

from core_k import *
from arms import DEFAULT, OURS, base_arm, canonical_arm, kof
import json
import time
import argparse
import itertools
import csv
import networkx

ARMS = (
    *OURS,
    "central",
    "serial",
    "plain",
    "iid",
    "dual",
    "front",
    "half",
    "front_half",
    "late",
    "skew",
    "dual5",
    "front5",
    "half5",
    "front_half5",
    "dual9",
    "front9",
    "half9",
    "front_half9",
)
RECIPES = ("base", "aug", "pool1", "aug_pool1")


def dp_of(arm):
    """Plain-path baseline arms: dpf_<100*sigma> (heuristic forward noise) / dpb_<100*sigma> (backward),
    dpc_{j,f,b}<eps> (noise calibration: per-target clip + calibrated Gaussian) and npk_<100*lam> (label distance correlation)."""
    b = base_arm(arm)
    if b.startswith("dpf_"):
        return ("f", int(b[4:]) / 100)
    if b.startswith("dpb_"):
        return ("b", int(b[4:]) / 100)
    if b.startswith("dpc_"):
        t = b.split("_", 1)[1]
        return ("c" + t[0], float(t[1:]))
    if b.startswith("npk_"):
        return ("nopeek", int(b[4:]) / 100)
    if b.startswith("marv_"):
        return ("marvell", int(b[5:]) / 100)
    return None


def config(arm, ep):
    b = base_arm(arm)
    dp = dp_of(arm)
    if b == "skew":
        return (False, False, "skew", kof(arm), None)
    return (
        b not in ("central", "serial", "plain", "iid") and dp is None,
        b in ("front", "ours_rotation", "front_half") or (b == "late" and ep >= 5),
        "skew"
        if b in ("ours", "ours_rotation", "late")
        else ("half" if b in ("half", "front_half") else "true"),
        kof(arm),
        dp,
    )


def model(seed, recipe, arch="resnet18"):
    T.manual_seed(seed)
    if arch == "vgg11":
        net = tv.models.vgg11_bn(weights=tv.models.VGG11_BN_Weights.IMAGENET1K_V1)
        net.classifier = T.nn.Sequential(
            T.nn.Linear(512, 10)
        )  # replaces the 4096-wide ImageNet head
        net._arch = "vgg11"
        return net.to(p.dev).eval()
    net = tv.models.resnet18(weights=tv.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = T.nn.Linear(512, 10)
    net._arch = "resnet18"
    if recipe.endswith("pool1"):
        net.maxpool.stride = 1
    return net.to(p.dev).eval()


def optimizer(net):
    if getattr(net, "_arch", "resnet18") == "vgg11":
        return T.optim.AdamW(
            [
                dict(params=list(net.features[:15].parameters()), lr=5e-5),
                dict(params=list(net.features[15:].parameters()), lr=1e-4),
                dict(params=net.classifier.parameters(), lr=1e-3),
            ],
            weight_decay=1e-4,
        )
    return T.optim.AdamW(
        [
            dict(
                params=[
                    v for k, v in net.named_parameters() if not k.startswith(("fc.", "layer4."))
                ],
                lr=5e-5,
            ),
            dict(params=net.layer4.parameters(), lr=1e-4),
            dict(params=net.fc.parameters(), lr=1e-3),
        ],
        weight_decay=1e-4,
    )


def step(net, opt, fetch, ids, key, seed, recipe, cfg, gen):
    mixed, rot, mode, k, dp = cfg
    x, y = fetch(ids if mixed else ids[:1], (seed, key) if recipe.startswith("aug") else None)
    opt.zero_grad(set_to_none=True)
    h = head(net, x)
    if dp is not None and dp[0] == "f":
        h = dp_noise(h, dp[1], seed, key)
    elif dp is not None and dp[0] in ("cf", "cj"):
        h = dp_clip_noise(h, DPC_H, dp_sigma(dp[1] / 2 if dp[0] == "cj" else dp[1]), seed, key)
    if mixed:
        Y, z, ctx, R = finish_k(net, h.unflatten(0, (k, 32)), seed, seed, key, rot, gen)
        leaf = z.detach().requires_grad_()
        logits = tail(net, compensate(leaf, R))
        loss = F.cross_entropy(logits, y)
        loss.backward()
        g = leaf.grad.double().flatten(1)
        if mode == "skew":
            g = 0.25 * g + (3**0.5 / 4) * p.skew(g, seed, key)
        elif mode == "half":
            g = g * 0.5
        Y.backward(pk.encode_k(g.reshape_as(leaf), ctx))
    elif mode == "skew":
        # ablation: single mechanism 2 only (plain protocol, client returns the skewed gradient H(g))
        Y = middle(net, h)
        leaf = Y.detach().requires_grad_()
        logits = tail(net, leaf)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        g = leaf.grad.double().flatten(1)
        g = 0.25 * g + (3**0.5 / 4) * p.skew(g, seed, key)
        Y.backward(g.reshape_as(leaf).to(leaf.dtype))
    elif dp is not None and dp[0] in ("b", "cf", "cb", "cj", "nopeek", "marvell"):
        Y = middle(net, h)
        leaf = Y.detach().requires_grad_()
        logits = tail(net, leaf)
        loss = F.cross_entropy(logits, y)
        if dp[0] == "nopeek":
            loss = loss + dp[1] * dcor(h.flatten(1).float(), F.one_hot(y, 10).float())
        loss.backward(retain_graph=(dp[0] == "nopeek"))
        g = leaf.grad
        if dp[0] == "b":
            g = dp_noise(g, dp[1], seed, key)
        elif dp[0] in ("cb", "cj"):
            g = dp_clip_noise(g, DPC_G, dp_sigma(dp[1] / 2 if dp[0] == "cj" else dp[1]), seed, key)
        elif dp[0] == "marvell":
            mg = T.Generator(device=g.device).manual_seed(int((seed * 1000003 + key) % (2**63)))
            g = marvell_noise(g.reshape(g.shape[0], -1).float(), y, dp[1], mg).reshape_as(g)
        Y.backward(g)
    else:
        Y = middle(net, h)
        logits = tail(net, Y)
        loss = F.cross_entropy(logits, y)
        loss.backward()
    opt.step()
    payload = 2 * (h.numel() + Y.numel()) * 4 // 32
    return T.stack((loss.detach(), (logits.argmax(1) == y).float().mean())), payload


def batchgen(seed, ep, b, c):
    return T.Generator(device=p.dev).manual_seed(97210000 + seed * 1000 + ep * 100 + b * 4 + c)


def block(net, part, fetch, seed, ep, b, recipe, arm, opt=None):
    local = arm not in ("central", "serial")
    if local:
        start = [v.detach().clone() for v in net.parameters()]
        avg = [T.zeros_like(v) for v in start]
    nums = []
    for c, chunk in enumerate(part):
        if local:
            with T.no_grad():
                for v, w in zip(net.parameters(), start):
                    v.copy_(w)
        if arm != "central":
            opt = optimizer(net)
        gen = batchgen(seed, ep, b, c)
        for kk, ids in chunk:
            val, payload = step(net, opt, fetch, ids, kk, seed, recipe, config(arm, ep), gen)
            nums.append(val)
        if local:
            with T.no_grad():
                for v, w in zip(net.parameters(), avg):
                    w.add_(v, alpha=0.25)
    if local:
        with T.no_grad():
            for v, w in zip(net.parameters(), avg):
                v.copy_(w)
    a = T.stack(nums).mean(0)
    if not T.isfinite(a).all():
        raise ValueError("nonfinite training")
    return a, 0 if arm in ("central", "serial") else payload


@T.no_grad()
def evaluate(net, fetch, val, cfg):
    mixed, rot, _, k, dp = cfg
    totals = []
    for mi, s in itertools.product([473101, 473102], [751, 967]) if mixed else [(0, 0)]:
        for n in range(val.shape[1]):
            x, y = fetch(val[:, n] if mixed else val[:1, n])
            h = head(net, x)
            if dp is not None and dp[0] == "f":
                h = dp_noise(h, dp[1], 640037, 90000 + n)
            elif dp is not None and dp[0] in ("cf", "cj"):
                h = dp_clip_noise(
                    h, DPC_H, dp_sigma(dp[1] / 2 if dp[0] == "cj" else dp[1]), 640037, 90000 + n
                )
            if mixed:
                _, z, _, R = finish_k(net, h.unflatten(0, (k, 32)), mi, s, 42001000 + n, rot)
                logits = tail(net, compensate(z, R))
            else:
                logits = tail(net, middle(net, h))
            totals.append(
                T.stack([F.cross_entropy(logits, y), (logits.argmax(1) == y).float().mean()])
            )
    a = T.stack(totals).mean(0)
    if not T.isfinite(a).all():
        raise ValueError("nonfinite dev")
    return a.tolist()


def long_plan_k(seed, y, t, u, k):
    """protocol.long_plan with k-1 aux streams per step (ids (k, 32))."""
    rng = np.random.default_rng([seed, 4187])
    pref = rng.dirichlet([0.5] * 4, size=10)
    slots = np.full(4, 9216)
    lst = [[] for i in range(4)]
    for i in rng.permutation(t):
        pp = pref[y[i]] * slots
        c = int(rng.choice(4, p=pp / pp.sum()))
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
                        np.vstack([z, rng.choice(su[c], (k - 1, 32), replace=False)]),
                    )
                    for j, z in enumerate(ts)
                ]
            )
        yield [[part[j : j + 32] for part in parts] for j in range(0, 288, 32)]


def plan(seed, labels, t, u, k):
    for ep, parts in enumerate(long_plan_k(seed, labels, t, u, k), 1):
        ids = np.stack([x for part in parts for chunk in part for _, x in chunk])
        assert ids.shape == (1152, k, 32) and np.array_equal(np.sort(ids[:, 0].ravel()), np.sort(t))
        yield ep, parts, hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()


def shuffled_clients(parts, t, seed):
    m = np.arange(50000)
    m[t] = np.random.default_rng([seed, 381]).permutation(t)
    return [[[(kk, m[x[:1]]) for kk, x in chunk] for chunk in part] for part in parts]


def centralized(parts, seed, ep):
    ids = np.stack([x[0] for part in parts for chunk in part for _, x in chunk])
    ids = np.random.default_rng([seed, ep, 198]).permutation(ids.ravel()).reshape(9, 4, 32, 1, 32)
    return [
        [[(kk, ids[b, c, i]) for i, (kk, _) in enumerate(chunk)] for c, chunk in enumerate(part)]
        for b, part in enumerate(parts)
    ]


def persist(save, net, opt, history, meta):
    tmp = save.with_suffix(".tmp")
    T.save(
        dict(
            meta=meta,
            history=history,
            model=net.state_dict(),
            opt=opt.state_dict() if opt else None,
        ),
        tmp,
    )
    os.replace(tmp, save)


def restore(save, net, opt, meta):
    if not save.is_file():
        return []
    r = T.load(save, weights_only=True, map_location=p.dev)
    if r["meta"] != meta:
        raise RuntimeError("checkpoint configuration differs")
    net.load_state_dict(r["model"])
    if opt:
        opt.load_state_dict(r["opt"])
    assert fingerprint(net.state_dict()) == r["history"][-1]["end"]
    return r["history"]


def summary(root):
    rows = []
    for f in sorted(root.glob("*.pt")):
        for row in T.load(f, map_location="cpu", weights_only=True)["history"]:
            rows.append({**row, "arm": canonical_arm(row["arm"])})
    if rows:
        with (root / "epochs.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


def run(args):
    init(args.device)
    roots = {}
    seed = args.seed
    jobs = [(canonical_arm(arm), recipe) for arm, recipe in (s.split(".") for s in args.jobs)]
    if len(set(jobs)) != len(jobs):
        raise ValueError("Duplicate training configuration")
    assert all((a in ARMS or dp_of(a) is not None) and r in RECIPES for a, r in jobs)
    for kk in sorted({kof(a) for a, _ in jobs}):
        roots[kk] = data(kk, ds=args.data)
    root = Path(args.out)
    root.mkdir(exist_ok=True, parents=True)
    code = hashlib.sha256(
        b"".join(
            Path(f).read_bytes()
            for f in [
                D / "train_k.py",
                D / "arms.py",
                D / "protocol_k.py",
                D / "core_k.py",
                Path(p.__file__),
            ]
        )
    ).hexdigest()
    gpu = p.dev == "cuda"
    env = dict(
        torch=str(T.__version__),
        torchvision=str(tv.__version__),
        np=np.__version__,
        nx=networkx.__version__,
        device=T.cuda.get_device_name() if gpu else "cpu",
    )
    if not (root / "env.json").exists():
        (root / "env.json").write_text(json.dumps(dict(**env, code=code), indent=2))
    elif json.loads((root / "env.json").read_text()) != dict(**env, code=code):
        raise RuntimeError("Use a new output directory for a different environment.")
    summary(root)
    print("ENV", env, flush=True)
    clock = time.monotonic()
    plans = {kk: plan(seed, roots[kk][1], roots[kk][2], roots[kk][3], kk) for kk in roots}
    for ep in range(1, args.epochs + 1):
        cur = {kk: next(plans[kk]) for kk in roots}
        for arm, recipe in jobs:
            kk = kof(arm)
            fetch, labels, t, u, val = roots[kk]
            _, parts, ids_hash = cur[kk]
            save = root / f"{seed}_{arm}_{recipe}.pt"
            meta = dict(
                arm=arm, recipe=recipe, seed=seed, data=args.data, arch=args.arch, code=code, **env
            )
            net = model(seed, recipe, args.arch)
            opt = optimizer(net) if arm == "central" else None
            hist = restore(save, net, opt, meta)
            if len(hist) >= ep:
                assert hist[ep - 1]["schedule"] == ids_hash
                del net, opt
                continue
            if len(hist) != ep - 1:
                raise RuntimeError("incomplete trajectory")
            if gpu:
                T.cuda.reset_peak_memory_stats()
            tic = time.monotonic()
            start = fingerprint(net.state_dict())
            nums = []
            used = (
                centralized(parts, seed, ep)
                if arm == "central"
                else shuffled_clients(parts, t, seed)
                if arm == "iid"
                else parts
            )
            targets = np.stack([x[0] for block0 in used for c in block0 for _, x in c])
            assert np.array_equal(np.sort(targets.ravel()), np.sort(t))
            actual = hashlib.sha256(targets.astype("<i8").tobytes()).hexdigest()
            for b, part in enumerate(used):
                q, size = block(net, part, fetch, seed, ep, b, recipe, arm, opt)
                nums.append(q)
                print(
                    "BLOCK",
                    seed,
                    arm,
                    recipe,
                    ep,
                    b + 1,
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
            devloss, acc = evaluate(net, fetch, val, config(arm, ep))
            loss, trainacc = T.stack(nums).mean(0).tolist()
            end = fingerprint(net.state_dict())
            row = dict(
                seed=seed,
                arm=arm,
                recipe=recipe,
                epoch=ep,
                dev_pct=100 * acc,
                dev_loss=devloss,
                train_pct=100 * trainacc,
                train_loss=loss,
                seconds=time.monotonic() - tic,
                MB_peak=T.cuda.max_memory_allocated() / 2**20 if gpu else None,
                split_bytes=size if arm != "serial" else 0,
                schedule=ids_hash,
                target_order=actual,
                start=start,
                end=end,
                code=code,
            )
            hist.append(row)
            persist(save, net, opt, hist, meta)
            summary(root)
            print("SAVED", row, flush=True)
            del net, opt
            if args.minutes and time.monotonic() - clock >= args.minutes * 60:
                print("TIME BUDGET: stopped at an epoch boundary", flush=True)
                return


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=640037)
    a.add_argument("--epochs", type=int, choices=range(1, 9), default=3)
    a.add_argument("--minutes", type=float, default=30)
    a.add_argument("--out", default="results")
    a.add_argument(
        "--jobs",
        nargs="+",
        default=[DEFAULT + ".pool1"],
        help="e.g. ours_k5.pool1 or ours_rotation_k5.pool1",
    )
    a.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    a.add_argument("--data", choices=["cifar10", "svhn"], default="cifar10")
    a.add_argument("--arch", choices=["resnet18", "vgg11"], default="resnet18")
    run(a.parse_args())
