import os
import json
import shutil
import argparse
from pathlib import Path
import subprocess
from typing import List
from agents import Agent, Runner, FileSearchTool, ModelSettings, SQLiteSession
from openai.types.shared import Reasoning
from pydantic import BaseModel, Field
from openai import OpenAI
import yaml
import time
import pandas as pd
import numpy as np

import impl_class, helper

def main(cfg, idea, outdir):
    MODEL = cfg.get("MODEL", "gpt-5")
    target_file = cfg["target_file"]
    bench_tag = cfg["bench_tag"]

    max_impl_repetition = cfg.get("max_impl_repetition",3)
    max_debug_repetition = cfg.get("max_debug_repetition",5)
    max_approx_improve_repetition = cfg.get("max_approx_improve_repetition",10)

    idea_dirname = "idea_dir"

    qc_implementer = Agent(
        name="Quantum Chemistry Researcher",
        instructions="You are the researcher of computational chemistry.",
        output_type=impl_class.FirstImplementation,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium"), verbosity="medium"
        ),
        model=MODEL,
    )
    
    out_dir = Path(f"impl_idea/{idea}/{outdir}")
    if out_dir.exists():
        print(f"{out_dir} already exist. Please change out_dir.")
        exit() # debug
    else:
        out_dir.mkdir(parents=True)

    # 1. Implement the approximation method into the original code.

    start_time1 = time.time()  
    with open(target_file, "r") as f:
        original_code = f.read()
    with open(f"{idea_dirname}/{idea}/approximation.txt", "r") as f:
        approximation_method = f.read()
    generated_file_names = impl_class.introduce_approximation(qc_implementer, out_dir, original_code, approximation_method, max_impl_repetition)

    shutil.copy("run_test.py", out_dir / "run_test.py")
    log_file_names, error_file_names = helper.run_all_test(out_dir, bench_tag, timeout=600)
    
    copy_list = generated_file_names + log_file_names + error_file_names
    
    save_dir = Path(out_dir / "init")
    save_dir.mkdir(exist_ok=True)
    for file_name in copy_list:
        shutil.copy(out_dir / file_name, save_dir / file_name)
    end_time1 = time.time()
    print("Section1 time", end_time1-start_time1)

    # 2. Add debug function to examine whether the approximation method is functioning correctly.
    start_time2 = time.time()
    impl_code_file_name = generated_file_names[1]
    qc_debug_agent = Agent(
        name="Quantum Chemistry Researcher",
        instructions="You are the researcher of computational chemistry.",
        output_type=impl_class.DebugAnalysis,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium"), verbosity="medium"
        ),
        model=MODEL,
    )

    debug_pass = False
    for it in range(max_debug_repetition):
        print(f"Debug printing trial: {it + 1}/{max_debug_repetition}")
        impl_code = (out_dir / impl_code_file_name).read_text()
        debug_enough, generated_file_names = impl_class.introduce_debug_print(qc_debug_agent, out_dir, impl_code, approximation_method, log_file_names, error_file_names, max_impl_repetition)
        log_file_names, error_file_names = helper.run_all_test(out_dir, bench_tag, timeout=600)
    
        copy_list = generated_file_names + log_file_names + error_file_names
    
        save_dir = Path(out_dir / f"debug{it + 1:02d}")
        save_dir.mkdir(exist_ok=True)
        for file in copy_list:
            shutil.copy(out_dir / file, save_dir / file)
        print("Is Debug enough?: ", debug_enough)
        if debug_enough:
            debug_pass = True
            break
    end_time2 = time.time()
    print("Section2 time", end_time2-start_time2)
    if not(debug_pass):
        print("Failed to add sufficient debug function.")
        exit()

    # 3. Identify whether the approximation method was effective based on the debug logs.
    start_time3 = time.time()
    
    qc_approx_agent = Agent(
        name="Quantum Chemistry Researcher",
        instructions="You are the researcher of computational chemistry.",
        output_type=impl_class.ApproximationAnalysis,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium"), verbosity="medium"
        ),
        model=MODEL,
    )
    impl_code_file_name = generated_file_names[1]

    improve_pass = False
    for it in range(max_approx_improve_repetition):
        print(f"Approximation effectiveness trial: {it + 1}/{max_approx_improve_repetition}")
        impl_code = (out_dir / impl_code_file_name).read_text()
        approx_enough, generated_file_names = impl_class.make_approx_effective(qc_approx_agent, out_dir, impl_code, approximation_method, log_file_names, error_file_names, max_impl_repetition)
        log_file_names, error_file_names = helper.run_all_test(out_dir, bench_tag, timeout=600)
        copy_list = generated_file_names + log_file_names + error_file_names
        save_dir = Path(out_dir / f"improve{it + 1:02d}")
        save_dir.mkdir(exist_ok=True)
        for file_name in copy_list:
            shutil.copy(out_dir / file_name, save_dir / file_name)
        print("Is Approximation effective?: ", approx_enough)
        if approx_enough:
            improve_pass = True
            break
        
    end_time3 = time.time()
    print("Section3 time", end_time3-start_time3)
    if not(improve_pass):
        print("Failed to add effective approximation function.")
        exit()

    # 4. Measure benchmark
    start_time4 = time.time()
    bench_dir = Path(out_dir / f"last_bench")
    bench_dir.mkdir(exist_ok=True)
    shutil.copy(out_dir / "run_test.py", bench_dir/"run_test.py")
    shutil.copy(out_dir / "implemented_code.py", bench_dir/"implemented_code.py")
    bench_times = 10
    full_time_list, approx_time_list = helper.run_benchmark(bench_dir, bench_tag, bench_times)
    
    df = pd.DataFrame({"trial":np.arange(1, bench_times+1), "approx": approx_time_list})
    df.to_csv(out_dir/"last_bench_timing.csv", index=False, float_format="%.6f")
    end_time4 = time.time()
    print("Section4 time", end_time4-start_time4)

def load_config(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--idea", required=True)
    p.add_argument("--outdir", required=True)
    args = p.parse_args()

    cfg = load_config(Path(args.config))
    
    main(cfg, args.idea, args.outdir)
