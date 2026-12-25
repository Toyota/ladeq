import shutil
import argparse
from pathlib import Path
import yaml
import time
import pandas as pd
import numpy as np

import helper


def main(cfg):
    target_file = cfg["target_file"]
    bench_tag = cfg["bench_tag"]
    out_dir = Path(f"impl_idea/ref")
    bench_dir = Path(out_dir / f"last_bench")
    if out_dir.exists():
        print(f"{out_dir} already exist. Please change out_dir.")
        exit() # debug
    else:
        out_dir.mkdir(parents=True)
        bench_dir.mkdir()
    start_time1 = time.time()

    shutil.copy("run_test.py", bench_dir / "run_test.py")
    shutil.copy(target_file, bench_dir/"implemented_code.py")
    bench_times = 10
    full_time_list, approx_time_list = helper.run_benchmark(bench_dir, bench_tag, bench_times, approx=False, full=True)
    df = pd.DataFrame({"trial":np.arange(1, bench_times+1), "noapprox":full_time_list})
    df.to_csv(out_dir/"last_bench_timing.csv", index=False, float_format="%.6f")
    end_time1 = time.time()
    print("Section1 time", end_time1-start_time1)

def load_config(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()

    cfg = load_config(Path(args.config))
    
    main(cfg)
