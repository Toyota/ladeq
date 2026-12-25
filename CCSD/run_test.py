import os, tempfile

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"  # MKL のとき
os.environ["OPENBLAS_NUM_THREADS"] = "1"  # OpenBLAS のとき
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from pyscf import lib

tmpdir = tempfile.mkdtemp()
os.environ["PYSCF_TMPDIR"] = tmpdir
lib.param.TMPDIR = tmpdir
import time

from implemented_code import run
import sys

argv = sys.argv
assert len(argv) > 1, "Please specify test name"
test_name = argv[1]
if len(argv) > 2 and "debug" in argv:
    debug_mode = True
else:
    debug_mode = False

if len(argv) > 2 and "approximate" in argv:
    approx_mode = True
else:
    approx_mode = False

print(f"Debug mode: {debug_mode}, Approximate mode: {approx_mode}")
LADEQ_HOME = os.environ.get(f"LADEQ_HOME", None)

n_test = 1
for i in range(1, n_test + 1):
    coord_file = (
        f"{LADEQ_HOME}/benchmark/{test_name}/test_{i:02d}_input.txt"
    )
    with open(coord_file, "r") as f:
        coord = f.read()
    basis = "STO-3G"
    ref_ene_file = (
        f"{LADEQ_HOME}/benchmark/{test_name}/test_{i:02d}_output.txt"
    )
    with open(ref_ene_file, "r") as f:
        ref_energy = float(f.read().strip())
    energy = run(coord, basis, debug=debug_mode, approximate=approx_mode)
    print(
        f"Test case {i}: \nComputed energy: {energy:.9f}\nReference energy: {ref_energy:.9f}\nDiff: {energy - ref_energy:.9f}\n"
    )
    print("---------------------------------")
