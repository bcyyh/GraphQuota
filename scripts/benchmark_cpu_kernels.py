"""Actual cached CoreLock and Arrival CPU kernels; no labels or model forwards."""
from pathlib import Path
import os, sys, json, hashlib, ast, time, platform, unicodedata

os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
sys.dont_write_bytecode = True
import numpy as np

R = Path(__file__).resolve().parent
O = R / "cpu_kernel_benchmark"
O.mkdir(exist_ok=True)
read = lambda p: json.loads(p.read_text(encoding="utf8"))


def write(n, x):
    (O / n).write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding="utf8")


manifest = read(R / "cpu_sources/manifest.json")
ns = {"np": np, "unicodedata": unicodedata}
for name in ["slse.py", "safe_hybrid.py", "corelock.py", "arrival.py"]:
    p = R / "cpu_sources" / name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest[name]
    tree = ast.parse(p.read_text(encoding="utf8"))
    tree.body = [z for z in tree.body if not (isinstance(z, ast.ImportFrom) and z.level)]
    exec(compile(tree, str(p), "exec"), ns)


def stats(x):
    return dict(
        mean_ms=float(np.mean(x)),
        p50_ms=float(np.percentile(x, 50)),
        p95_ms=float(np.percentile(x, 95)),
    )


G = Path("./workspace/experiments/generated")
proto = read(G / "m21_sptri_20261024/protocol.json")
gate = read(G / "m21_sptri_20261024/m21_policy.json")["selected"]["M21a_CoreLock_M17_2Step"][
    "gate2"
]
panel = read(R / "public_cpu_kernel_panel.json")["rows"]
frames = []
opened = []
for row in panel:
    p = G / "m19_tri_20261024/eval_second/actions" / row["source_path"]
    with np.load(p, allow_pickle=False) as z:
        f = {
            k: z[k].copy() for k in ["pool", "scores", "state", "outs", "ins", "raw", "m17", "m18"]
        }
    frames.append((row, f))
    opened.append(dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
lat = []
stability = []
errors = []
for i, (row, f) in enumerate(frames):
    core = row["core_ids"]
    t = time.perf_counter_ns()
    s = ns["select_corelock"](f, core, proto["eta"], proto["floor17"], proto["floor18"])
    ms = (time.perf_counter_ns() - t) / 1e6
    for k in [
        "winner",
        "raw_winner",
        "eligible",
        "guard17",
        "guard18",
        "legal_pairs",
        "locked_ids",
    ]:
        assert s[k] == row["expected"][k], (row["id"], k)
    errors.append(abs(s["score"] - row["expected"]["score"]))
    assert errors[-1] < 1e-8
    assert (s["eligible"] and s["score"] > gate) == row["expected_acted"]
    if i >= 8:
        lat.append(dict(id=row["id"], ms=ms, legal_pairs=s["legal_pairs"]))
for row, f in frames[8:]:
    v = []
    for rep in range(20):
        t = time.perf_counter_ns()
        s = ns["select_corelock"](
            f, row["core_ids"], proto["eta"], proto["floor17"], proto["floor18"]
        )
        v.append((time.perf_counter_ns() - t) / 1e6)
    stability.append(dict(id=row["id"], median20_ms=float(np.median(v)), samples=v))
core = dict(
    N=100,
    warmup=8,
    primary=stats([z["ms"] for z in lat]),
    rows=lat,
    stability_20_replays=stats([z["median20_ms"] for z in stability]),
    stability_rows=stability,
    max_saved_score_error=max(errors),
    all108_winner_guard_gate_replays_exact=True,
    scope="Cached raw/head scores -> CoreLock legality mask + anchored ranking + guard + final Gate2. Excludes head feature/model computation, file I/O and all CE/GPU work. Historical first-step-executed states only.",
)
J = Path("./workspace/transfer")
V = Path("./workspace/hotpot")
sel = read(V / "benchmark/selected_public_indices.json")
policy = read(R / "arrival_policy.json")["selected"]
arrival = []
for j, i in enumerate(sel["warmup"] + sel["measured"]):
    row = read(J / "control_states/dev" / f"{i:05d}.json")
    r = dict(
        records=row["records"],
        arms=dict(M21a=row["arms"]["Full_M21a_Arrival"], Pointwise=row["pointwise_source"]),
    )
    t = time.perf_counter_ns()
    f = ns["public_features"](r, "M21a")
    t1 = time.perf_counter_ns()
    ix = ns["rank_batch"](ns["stack_features"]([f]), policy)[0]
    t2 = time.perf_counter_ns()
    assert [f["ids"][int(k)] for k in ix] == row["arms"]["Full_M21a_Arrival"]["export_final"]
    if j >= 8:
        arrival.append(
            dict(
                index=i,
                features_ms=(t1 - t) / 1e6,
                selection_ms=(t2 - t1) / 1e6,
                total_ms=(t2 - t) / 1e6,
            )
        )
arr = dict(
    N=100,
    warmup=8,
    rows=arrival,
    metrics={
        k: stats([z[k] for z in arrival]) for k in ["features_ms", "selection_ms", "total_ms"]
    },
    all108_export_replays_exact=True,
    scope="Server CPU real public cache -> Arrival features and top5 ordering; excludes model scoring and I/O.",
)
write(
    "results.json",
    dict(
        status="PASS_MEASURED_REAL_CACHED_KERNELS",
        corelock=core,
        arrival=arr,
        sources=manifest,
        opened_action_frames=opened,
        platform=platform.platform(),
        cpu=platform.processor(),
        affinity=sorted(os.sched_getaffinity(0)),
        numpy=np.__version__,
        new_model_forward_calls=0,
        label_files_opened=0,
        performance_warning="Standalone CPU kernels. Do not add them again to archived assembler time, which already includes replacement logic.",
    ),
)
print("CORELOCK_CPU", core["primary"], "ARRIVAL_CPU", arr["metrics"]["total_ms"], flush=True)
