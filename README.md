# LADeQ

## Overview
LADeQ (LLM-guided Automatic approximation Design for Quantum chemistry) is a framework for test-time discovery of approximation algorithms in quantum chemistry.

Instead of choosing from a predefined set of approximation methods or training a surrogate model, LADeQ uses the reasoning capabilities of LLMs to construct approximation algorithms directly within existing electronic-structure solvers. It explores algorithmic ideas across scientific disciplines, translates them into executable code, and uses feedback from actual simulations to refine them toward specified accuracy and runtime targets.

This enables on-demand, objective-driven approximation design without task-specific training or curated datasets. The resulting implementations are transparent and inspectable, with quantitatively evaluated accuracy–efficiency trade-offs.

This repository contains the authors' implementation of [LLM-Guided Test-Time Discovery of Quantum-Chemical Approximation Algorithms](https://arxiv.org/abs/2606.20729), with PySCF-based solvers for coupled-cluster singles and doubles (CCSD) and configuration interaction singles and doubles (CISD).

![Overview of the LADeQ workflow.](docs/overview.png)

The LADeQ workflow:

1. **Propose.** A large language model examines the baseline solver and its execution trace, identifies a computational bottleneck, and proposes an approximation.
2. **Implement.** The model translates the proposal into Python code. Independent trials can produce different implementations of the same idea.
3. **Refine and evaluate.** LADeQ runs each candidate and uses diagnostic traces to refine the implementation. The final evaluation compares correlation energy and runtime with the unmodified solver; a faster result is useful only if it also meets the accuracy criterion.

## Installation

On Linux x86-64, install Git and [uv](https://docs.astral.sh/uv/), then run the following from the repository root:

```sh
git submodule update --init --recursive
uv sync --locked --managed-python
export LADEQ_HOME="$PWD"
export PYTHONPATH="$LADEQ_HOME/src${PYTHONPATH:+:$PYTHONPATH}"
```

## Usage

### Run a baseline without an API key

The following example runs the unmodified CISD solver on the development molecule (Test01, C₁₅H₃₂) with the STO-3G basis. The driver imports the solver as `implemented_code.py`, so the example copies it into a working directory under that name.

```sh
mkdir -p work/baseline
cp CISD/run_test.py work/baseline/
cp CISD/cisd.py work/baseline/implemented_code.py
uv run --locked python work/baseline/run_test.py cisd
```

The driver prints the computed and reference correlation energies in hartree. `CISD time` is the wall-clock time in seconds for the correlation calculation, excluding the preceding Hartree–Fock calculation.

To evaluate a saved CISD candidate on the same input, review its benchmarked `implemented_code.py` and place it in `work/candidate/`. Then run:

```sh
cp CISD/run_test.py work/candidate/
uv run --locked python work/candidate/run_test.py cisd approximate
```

### Generate and benchmark a new approximation

This example proposes one approximation and runs one implementation trial. Use a disposable, isolated environment: this stage executes model-generated Python. Set `OPENAI_API_KEY` in that environment. The search sends solver source and diagnostic output to OpenAI and incurs API charges.

```sh
cd CISD
uv run --locked python ../script/blush_idea.py --config config.yaml
uv run --locked python ../script/impl_idea.py --config config.yaml --idea idea_01 --outdir out001
```

The proposal is saved to `idea_dir/idea_01/approximation.txt`. If the trial reaches the final benchmark, `impl_idea/idea_01/out001/last_bench/implemented_code.py` contains the solver that was timed, and `last_bench_timing.csv` in `out001/` contains its ten measurements. To collect ten baseline measurements for comparison, run the following from the same `CISD/` directory:

```sh
uv run --locked python ../script/ref_benchmark.py --config config.yaml
```

Baseline timings are written to `impl_idea/ref/last_bench_timing.csv`. Use a fresh working copy for a new search; existing output directories are not overwritten.

For CCSD, run the same search commands from `CCSD/` instead. Each method includes `config.yaml` for a single proposal and `config.paper.yaml` for the paper’s 20-proposal setting. Implementation trials are launched separately. The implementations and measurements from the paper are distributed separately from this repository.

## Citation

If you use LADeQ or its generated implementations in your research, please cite the [paper](https://arxiv.org/abs/2606.20729):

```bibtex
@misc{hagai2026ladeq,
  author        = {Hagai, Masaya and Suzuki, Yuta and Murata, Tomoya and Kurita, Shuhei and Adachi, Masaki},
  title         = {{LLM}-Guided Test-Time Discovery of Quantum-Chemical Approximation Algorithms},
  year          = {2026},
  eprint        = {2606.20729},
  archivePrefix = {arXiv},
  primaryClass  = {physics.chem-ph},
  url           = {https://arxiv.org/abs/2606.20729}
}
```

## License

The LADeQ code is licensed under the [Apache License, Version 2.0](LICENSE).

Copyright © 2026 Toyota Motor Corporation for the original LADeQ code and its modifications to PySCF.

The benchmark solvers include code from [PySCF](https://github.com/pyscf/pyscf), also licensed under Apache-2.0. `CCSD/ccsd.py` adapts PySCF's `pyscf/cc/ccsd.py`; `CISD/cisd.py` adapts `pyscf/ci/cisd.py` and includes helpers from `pyscf/cc/ccsd.py`. The original PySCF code retains its upstream copyright. See [NOTICE](NOTICE) for the PySCF developers' attribution.
