import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from itertools import product
import numpy as np

from shinka.edit import apply_diff_patch
import os


def apply_patch(original_code_str, patch_str):
    tmp_orig = Path("temp_original.py")
    tmp_orig.write_text(
        "# EVOLVE-BLOCK-START\n" + original_code_str + "\n#EVOLVE-BLOCK-END"
    )
    result = apply_diff_patch(
        original_path=tmp_orig,
        patch_str=patch_str,
        patch_dir=None,
    )
    tmp_updated_str, num_applied, output_path, error, patch_txt, diff_path = result
    if error:
        raise RuntimeError(f"Error applying patch: {error}")
    os.remove(tmp_orig)
    # tmp_updated_str includes the EVOLVE-BLOCK comments, we need to remove them
    updated_str = "\n".join(
        tmp_updated_str.splitlines()[1:-1]
    )  # Remove first and last lines
    return updated_str


def run_test(
        out_dir: Path, log_file_name, error_file_name, bench_tag, debug=False, approximate=True, timeout=300, cwd='.',
):
    with (
        (out_dir / log_file_name).open("w") as out,
        (out_dir / error_file_name).open("w") as err,
    ):
        if debug:
            if approximate:
                subprocess.run(
                    ["python", "run_test.py", bench_tag, "debug", "approximate"],
                    cwd=out_dir,
                    stdout=out,
                    stderr=err,
                    timeout=timeout,
                )
            else:
                subprocess.run(
                    ["python", "run_test.py", bench_tag, "debug"],
                    cwd=out_dir,
                    stdout=out,
                    stderr=err,
                    timeout=timeout,
                )
        else:
            if approximate:
                subprocess.run(
                    ["python", "run_test.py", bench_tag, "approximate"],
                    cwd=out_dir,
                    stdout=out,
                    stderr=err,
                    timeout=timeout,
                )
            else:
                subprocess.run(
                    ["python", "run_test.py", bench_tag],
                    cwd=out_dir,
                    stdout=out,
                    stderr=err,
                    timeout=timeout,
                )

    with open(out_dir / error_file_name, "r") as f:
        err_result = f.read()
    if err_result.strip():
        print(f"🎯⚠️ Tested:   {out_dir}/run_test.py")
        return False

    with open(out_dir / log_file_name, "r") as f:
        log_result = f.readlines()
    for line in log_result:
        if line.strip().startswith("Result: Test case"):
            result = line.strip().split()[4]
            if result == "passed!":
                continue
            elif result == "failed!":
                print(f"🎯❌ Tested:   {out_dir}/run_test.py")
                return False
            else:
                raise ValueError(f"Unexpected result {line} in log_file_name")
    print(f"🎯⭕ Tested:   {out_dir}/run_test.py")
    return True

def _run_one(args):
    out_dir, bench_tag, debug, approximate, timeout = args
    log_file_name  = f"stdout{'d' if debug else ''}{'_approx' if approximate else ''}.log"
    error_file_name = f"stderr{'d' if debug else ''}{'_approx' if approximate else ''}.log"
    run_test(out_dir, log_file_name, error_file_name, bench_tag, debug=debug, approximate=approximate,timeout=timeout)
    return log_file_name, error_file_name

def run_all_test(out_dir: Path, bench_tag: str, processes: int | None = None, timeout=300):
    configs = [(out_dir, bench_tag, d, a, timeout) for d in [True, False] for a in [True, False]]  # 4通り
    max_workers = processes or min((os.cpu_count() or 1), len(configs))
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        results = list(ex.map(_run_one, configs, chunksize=1))
    log_file_names  = [r[0] for r in results]
    error_file_names = [r[1] for r in results]
    return log_file_names, error_file_names

def _run_one_bench(args):
    out_dir, bench_tag, approximate, num = args
    log_file_name  = f"stdout{'_approx' if approximate else ''}_{num:02d}.log"
    error_file_name = f"stderr{'_approx' if approximate else ''}_{num:02d}.log"
    run_test(out_dir, log_file_name, error_file_name, bench_tag, debug=False, approximate=approximate)
    time = check_time(out_dir, log_file_name)[0]
    return [approximate, time]

def run_benchmark(out_dir: Path, bench_tag: str, num_benchmark=10, approx = True, full=False):
    calc_type = []
    if approx:
        calc_type.append(True)
    if full:
        calc_type.append(False)
    if not(approx or full):
        raise RuntimeError # approx or full must be True
    
    configs = [(out_dir, bench_tag, a, num) for a in calc_type for num in range(num_benchmark)]

    max_parallel = 5
    max_workers = min([(os.cpu_count() or 1), len(configs),max_parallel])
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as ex:
        results = list(ex.map(_run_one_bench, configs, chunksize=1))
    full_time_list = []
    approx_time_list = []
    for appropriate, time in results:
        if appropriate:
            approx_time_list.append(time)
        else:
            full_time_list.append(time)
    approx_time_list = np.array(approx_time_list)
    full_time_list = np.array(full_time_list)
    return full_time_list, approx_time_list


def check_time(out_dir: Path, log_file_path: Path):
    with open(out_dir / log_file_path, "r") as f:
        log_lines = f.readlines()
    time_taken = None
    time_list = []
    for line in log_lines:
        if line.startswith("CISD time:") or line.startswith("CCSD time:"):
            time_str = line.split()[2]
            time_taken = float(time_str)
            time_list.append(time_taken)
    return time_list


def consult_result(out_dir: Path, log_file_name: str, time_ref_list) -> bool:
    with open(out_dir / log_file_name, "r") as f:
        log_result = f.readlines()
    res_compute_list = []
    res_ref_list = []
    time_compute_list = []
    for line in log_result:
        if line.strip().startswith("Computed energy:"):
            res_compute = float(line.split()[2])
            res_compute_list.append(res_compute)
        if line.strip().startswith("Reference energy:"):
            res_ref = float(line.split()[2])
            res_ref_list.append(res_ref)
        if line.strip().startswith("CCSD time:"):
            time_compute = float(line.split()[2])
            time_compute_list.append(time_compute)
    with open(out_dir / "result.csv", mode="w") as f:
        f.write(
            "Sample,Computed energy,Reference energy,Diff(%),Reference time,Computed time,Time Diff(%)\n"
        )
        for i in range(len(time_ref_list)):
            diff_perc = abs((res_compute_list[i] - res_ref_list[i]) / res_ref_list[i])
            time_diff_perc = (time_compute_list[i] - time_ref_list[i]) / time_ref_list[
                i
            ]
            f.write(
                f"{i + 1},{res_compute_list[i]:.5f},{res_ref_list[i]:.5f},{diff_perc:.5f},{time_ref_list[i]:.5f},{time_compute_list[i]:.5f},{time_diff_perc:.5f}\n"
            )


DIFF_FORMAT_INSTRUCTION = """
You don't need to write whole implementation code.
Instead, you need to write only the parts that are changed by the approximation method.
You must respond using the exact SEARCH/REPLACE diff format shown below to indicate changes in `updated_diff`:
<<<<<<< SEARCH
# Original code to find and replace (must match exactly including indentation)
=======
# New replacement code
>>>>>>> REPLACE


Example of a valid diff format:
<<<<<<< SEARCH
for i in range(m):
    for j in range(p):
        for k in range(n):
            C[i, j] += A[i, k] * B[k, j]
=======
# Reorder loops for better memory access pattern
for i in range(m):
    for k in range(n):
        for j in range(p):
            C[i, j] += A[i, k] * B[k, j]
>>>>>>> REPLACE

To avoid cosmetic changes from formatting, refrain from auto-formatting the code (apply it only when strictly necessary).
"""
