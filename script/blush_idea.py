import argparse
from pathlib import Path
import time
import shutil
from agents import Agent, Runner, FileSearchTool, ModelSettings
from openai.types.shared import Reasoning
from pydantic import BaseModel, Field
from openai import OpenAI
import yaml

import blush_class, helper


def load_config(path: Path) -> dict:
    with path.open("r",encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

def main(cfg):
    MODEL = cfg.get("MODEL", "gpt-5")
    target_file = cfg["target_file"]
    bench_tag = cfg["bench_tag"]
    max_suggestion = int(cfg.get("max_suggestion", 1))

    idea_dirname = "idea_dir"
    out_dir = Path(idea_dirname)

    if out_dir.exists():
        print("The ideas have been already generated. Finish this pipeline")
        exit()

    out_dir.mkdir(exist_ok=True)
    shutil.copy("run_test.py", out_dir / "run_test.py")
    shutil.copy(target_file, out_dir / "implemented_code.py")

    log_file_name = "log_with_debug.txt"
    error_file_name = "error_with_debug.txt"
    helper.run_test(out_dir=out_dir, log_file_name=log_file_name, error_file_name=error_file_name, bench_tag=bench_tag,debug=True, cwd=out_dir)

    client = OpenAI()

    qc_analyst = Agent(
        name="Quantum Chemistry Analyst",
        instructions="You are the researcher of computational chemistry.",
        output_type=blush_class.AnalysisResult,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium"), verbosity="medium"
        ),
        model=MODEL,
    )

    qc_researcher = Agent(
        name="Quantum Chemistry Researcher",
        instructions="You are the researcher of computational chemistry.",
        output_type=blush_class.Suggestion,
        model_settings=ModelSettings(
            reasoning=Reasoning(effort="medium"), verbosity="medium"
        ),
        model=MODEL,
    )

    # First, analyze the given quantum chemistry code
    st = time.time()
    analysis_report = blush_class.analyze_given_code(qc_analyst, out_dir, target_file, out_dir/log_file_name)
    et = time.time()
    print(f"Analysis Time: {et - st} sec")

    past_suggestions = []
    for i in range(max_suggestion):
        print(f"=== Idea {i + 1:02d} ===")
        out_subdir = out_dir / f"idea_{i + 1:02d}"
        out_subdir.mkdir(exist_ok=True)
        # Second, suggest new approximation method
        st = time.time()
        suggestion = blush_class.suggest_approximation_method(
            qc_researcher,
            analysis_report,
            out_subdir,
            target_file,
            past_suggestions,
        )
        et = time.time()
        print(f"Suggestion {i + 1:02d} Time: {et - st} sec")
        past_suggestions.append(suggestion.summary)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)

    args = p.parse_args()
    cfg = load_config(Path(args.config))
    
    main(cfg)
