"""자율주행 평가 스크립트 (빠른 lock-step 병렬 모드 / 실시간 50Hz --realtime 모드).

사용법 (github_release 또는 레포 루트에서, assignment1/.venv Python 사용):
  python tools/eval.py --seeds 1 2 3 4 --jobs 9
  python tools/eval.py --suite 32 --jobs 9
  python tools/eval.py --realtime --seeds 101 411 527
"""
import argparse
import csv
import json
import multiprocessing as mp
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = [
    "seed", "weather", "road_width", "finished", "progress", "lane_reward",
    "collision_count", "traffic_violations", "elapsed", "termination_reason",
    "step_ms_mean", "step_ms_p95",
]


def run_lockstep(args):
    seed, ort_threads = args
    code = f"""
import os, sys, time, numpy as np
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.path.insert(0, r"{ROOT / 'env'}")
sys.path.insert(0, r"{ROOT}")
from assignment3_sim import FinalDrivingEnv
from controller import AutonomousDriver

env = FinalDrivingEnv()
res = env.reset(seed={seed})
obs = res[0] if isinstance(res, tuple) else res
drv = AutonomousDriver(num_threads={ort_threads})
drv.perception.process(np.zeros((180, 320, 3), dtype=np.uint8))
drv = AutonomousDriver(num_threads={ort_threads})
times = []
info = {{}}
for _ in range(15000):
    vs = env.vehicle_state()
    t0 = time.perf_counter()
    act = drv.step(obs, float(vs["speed_kmh"]), float(vs["steering_deg"]))
    times.append((time.perf_counter() - t0) * 1000.0)
    obs, _, term, trunc, info = env.step(act)
    if term or trunc:
        break
arr = np.asarray(times, dtype=np.float64)
out = dict(
    seed={seed},
    weather=env.scenario.get("weather"),
    road_width=round(2.0 * env.half_width, 2),
    finished=(info.get("termination_reason") == "finished"),
    progress=round(float(info.get("progress", 0.0)), 2),
    lane_reward=round(float(info.get("lane_reward", 0.0)), 2),
    collision_count=int(info.get("collision_count", 0)),
    traffic_violations=int(info.get("traffic_violations", 0)),
    elapsed=round(float(info.get("elapsed", 0.0)), 2),
    termination_reason=info.get("termination_reason"),
    step_ms_mean=round(float(np.mean(arr)), 2) if len(arr) else None,
    step_ms_p95=round(float(np.percentile(arr, 95)), 2) if len(arr) else None,
)
env.close()
print("__JSON__" + json.dumps(out))
"""
    import json as _json
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(ROOT))
    for line in p.stdout.splitlines():
        if line.startswith("__JSON__"):
            return _json.loads(line[8:])
    return dict(seed=seed, finished=False, collision_count=99, traffic_violations=99,
                termination_reason=f"err:{p.returncode}", progress=0.0, lane_reward=0.0, elapsed=0.0)


def run_realtime(seed: int):
    p = subprocess.run([sys.executable, "launch.py", "--headless", "--seed", str(seed)],
                       capture_output=True, text=True, cwd=str(ROOT))
    m = re.search(r"로컬 결과:\s*(.+\.json)", p.stdout)
    if m:
        data = json.loads((ROOT / m.group(1).strip()).read_text(encoding="utf-8"))
        met = data["metrics"]
        return dict(
            seed=seed,
            weather=data.get("weather"),
            road_width=data.get("road_width"),
            finished=(met.get("termination_reason") == "finished"),
            progress=round(float(met.get("progress", 0.0)), 2),
            lane_reward=round(float(met.get("lane_reward", 0.0)), 2),
            collision_count=int(met.get("collision_count", 0)),
            traffic_violations=int(met.get("traffic_violations", 0)),
            elapsed=round(float(met.get("elapsed", 0.0)), 2),
            termination_reason=met.get("termination_reason"),
        )
    return dict(seed=seed, finished=False, collision_count=99, traffic_violations=99,
                termination_reason=f"err:{p.returncode}", progress=0.0, lane_reward=0.0, elapsed=0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["24", "32", "unseen16"], default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    if args.seeds is not None:
        seeds = args.seeds
    elif args.suite == "24":
        seeds = list(range(1, 25))
    elif args.suite == "32":
        seeds = list(range(1, 25)) + list(range(101, 109))
    elif args.suite == "unseen16":
        seeds = list(range(201, 217))
    else:
        seeds = list(range(1, 13))

    t0 = time.time()
    rows = []
    if args.realtime:
        for s in seeds:
            r = run_realtime(s)
            rows.append(r)
            print(f"[{len(rows)}/{len(seeds)}] Seed {r['seed']:3d}: lane={r['lane_reward']:6.2f}% hits={r['collision_count']} t={r['elapsed']:5.1f}s ({r['termination_reason']})", flush=True)
    elif args.jobs > 1:
        with mp.Pool(processes=args.jobs) as pool:
            for r in pool.imap_unordered(run_lockstep, [(s, args.threads) for s in seeds], chunksize=1):
                rows.append(r)
                print(f"[{len(rows)}/{len(seeds)}] Seed {r['seed']:3d}: lane={r['lane_reward']:6.2f}% hits={r['collision_count']} t={r['elapsed']:5.1f}s ({r['termination_reason']})", flush=True)
    else:
        for s in seeds:
            r = run_lockstep((s, args.threads))
            rows.append(r)
            print(f"[{len(rows)}/{len(seeds)}] Seed {r['seed']:3d}: lane={r['lane_reward']:6.2f}% hits={r['collision_count']} t={r['elapsed']:5.1f}s ({r['termination_reason']})", flush=True)

    rows.sort(key=lambda r: r["seed"])
    out_dir = ROOT / "output" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    fin = sum(1 for r in rows if r["finished"])
    hits = sum(r["collision_count"] for r in rows)
    red = sum(r["traffic_violations"] for r in rows)
    avg_lane = sum(r["lane_reward"] for r in rows) / max(1, n)
    avg_t = sum(r["elapsed"] for r in rows) / max(1, n)
    print(f"\nFinished: {fin}/{n} | Red: {red} | Avg Lane: {avg_lane:.2f}% | Total Hits: {hits} | Avg Time: {avg_t:.2f}s | Wall: {time.time()-t0:.1f}s")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
