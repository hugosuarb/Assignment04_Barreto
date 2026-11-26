import os
import sys
import math
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import psutil
import numpy as np
import dask.array as da
from dask.distributed import Client, LocalCluster


def generate_matrix_np(n, seed):
    flat = np.empty(n * n, dtype=np.float64)
    state = seed & 0xFFFFFFFFFFFFFFFF
    inv = 1.0 / 9007199254740992.0
    for idx in range(n * n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        flat[idx] = (state >> 11) * inv
    return flat.reshape((n, n))


def identity_matrix_np(n):
    return np.eye(n, dtype=np.float64)


def zero_matrix_np(n):
    return np.zeros((n, n), dtype=np.float64)


def get_pid_peak_kib(pid):
    try:
        proc = psutil.Process(pid)
        info = proc.memory_info()
        if hasattr(info, "peak_wset"):
            return float(info.peak_wset) / 1024.0
        return float(info.rss) / 1024.0
    except psutil.Error:
        return 0.0


def get_worker_peaks_kib(cluster, client):
    worker_pids = []
    for nanny in cluster.workers.values():
        proc_obj = getattr(nanny, "process", None)
        pid = getattr(proc_obj, "pid", None)
        if pid:
            worker_pids.append(pid)
    if not worker_pids:
        try:
            worker_pids = [c.pid for c in psutil.Process(os.getpid()).children(recursive=True)]
        except psutil.Error:
            worker_pids = []
    peaks = [get_pid_peak_kib(pid) for pid in worker_pids]
    peaks = [p for p in peaks if p > 0.0]
    if not peaks:
        workers_meta = client.scheduler_info().get("workers", {})
        peaks = [
            float(w.get("metrics", {}).get("memory", 0.0)) / 1024.0
            for w in workers_meta.values()
        ]
        peaks = [p for p in peaks if p > 0.0]
    return peaks


def build_distributed_arrays(client, A_np, B_np, grid_dim):
    n = A_np.shape[0]
    chunk_size = math.ceil(n / grid_dim)
    splits = [i * chunk_size for i in range(1, grid_dim) if i * chunk_size < n]
    a_row_splits = np.split(A_np, splits, axis=0)
    b_row_splits = np.split(B_np, splits, axis=0)

    a_blocks = []
    for r_block in a_row_splits:
        row_list = []
        for tile in np.split(r_block, splits, axis=1):
            c_tile = np.ascontiguousarray(tile)
            fut = client.scatter(c_tile, broadcast=False, hash=False)
            row_list.append(da.from_delayed(fut, shape=c_tile.shape, dtype=np.float64))
        a_blocks.append(row_list)

    b_blocks = []
    for r_block in b_row_splits:
        row_list = []
        for tile in np.split(r_block, splits, axis=1):
            c_tile = np.ascontiguousarray(tile)
            fut = client.scatter(c_tile, broadcast=False, hash=False)
            row_list.append(da.from_delayed(fut, shape=c_tile.shape, dtype=np.float64))
        b_blocks.append(row_list)

    A_da = da.block(a_blocks)
    B_da = da.block(b_blocks)
    return A_da, B_da


def run_distributed_matmul(client, A_np, B_np, grid_dim):
    t_scatter_0 = time.perf_counter()
    A_da, B_da = build_distributed_arrays(client, A_np, B_np, grid_dim)
    C_da = da.matmul(A_da, B_da)
    t_scatter_1 = time.perf_counter()

    t_comp_0 = time.perf_counter()
    C_res = C_da.compute()
    t_comp_1 = time.perf_counter()

    scatter_s = t_scatter_1 - t_scatter_0
    compute_collect_s = t_comp_1 - t_comp_0
    return C_res, scatter_s, compute_collect_s


def main():
    if len(sys.argv) < 8:
        sys.exit(1)

    mode = sys.argv[1]
    n = int(sys.argv[2])
    workers = int(sys.argv[3])
    grid_dim = int(sys.argv[4])
    warmup = int(sys.argv[5])
    reps = int(sys.argv[6])
    seed = int(sys.argv[7])

    if mode == "identity":
        A_np = generate_matrix_np(n, seed)
        B_np = identity_matrix_np(n)
    elif mode == "zero":
        A_np = generate_matrix_np(n, seed)
        B_np = zero_matrix_np(n)
    else:
        A_np = generate_matrix_np(n, seed)
        B_np = generate_matrix_np(n, seed + 1)

    t_setup_0 = time.perf_counter()
    cluster = LocalCluster(
        n_workers=workers,
        threads_per_worker=1,
        processes=True,
        dashboard_address=None
    )
    client = Client(cluster)
    t_setup_1 = time.perf_counter()
    setup_s = t_setup_1 - t_setup_0

    try:
        if mode == "identity":
            C_res, _, _ = run_distributed_matmul(client, A_np, B_np, grid_dim)
            max_diff = float(np.max(np.abs(C_res - A_np)))
            chk = float(np.sum(C_res))
            print(f"IDENTITY,{n},{workers},{grid_dim},{max_diff:.17e},{chk:.17e}")
            return

        if mode == "zero":
            C_res, _, _ = run_distributed_matmul(client, A_np, B_np, grid_dim)
            max_diff = float(np.max(np.abs(C_res)))
            chk = float(np.sum(C_res))
            print(f"ZERO,{n},{workers},{grid_dim},{max_diff:.17e},{chk:.17e}")
            return

        if mode == "dump":
            C_res, _, _ = run_distributed_matmul(client, A_np, B_np, grid_dim)
            flat = [f"{val:.17e}" for val in C_res.ravel()]
            print(",".join(flat))
            return

        for _ in range(warmup):
            _, _, _ = run_distributed_matmul(client, A_np, B_np, grid_dim)

        scatter_bytes = 2 * n * n * 8
        gather_bytes = n * n * 8

        for r in range(1, reps + 1):
            C_res, scatter_s, compute_collect_s = run_distributed_matmul(client, A_np, B_np, grid_dim)
            end_to_end_s = setup_s + scatter_s + compute_collect_s
            chk = float(np.sum(C_res))
            peaks = get_worker_peaks_kib(cluster, client)
            max_worker_kib = max(peaks) if peaks else 0.0
            sum_worker_kib = sum(peaks) if peaks else 0.0
            driver_kib = get_pid_peak_kib(os.getpid())
            print(
                f"Distributed_Dask,{n},float64,{workers},{grid_dim},{r},"
                f"{setup_s:.9f},{scatter_s:.9f},{compute_collect_s:.9f},{end_to_end_s:.9f},"
                f"{max_worker_kib:.2f},{sum_worker_kib:.2f},{driver_kib:.2f},"
                f"{scatter_bytes},{gather_bytes},{chk:.12e}"
            )
    finally:
        client.close()
        cluster.close()


if __name__ == "__main__":
    main()