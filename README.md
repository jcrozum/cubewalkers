![cubewalkers](https://repository-images.githubusercontent.com/515983983/3fc4e7c8-4be4-486c-a727-415c676afebb)
# cubewalkers
CUDA simulation of walkers on Boolean network state transition hypercubes. 

# citation
If you use `cubewalkers` in your research, please cite us and check out our paper! 

> KH Park, FX Costa, LM Rocha, R Albert, JC Rozum. Models of cell processes are far from the edge of chaos. PRX Life **1**, 023009 (2023) https://doi.org/10.1103/PRXLife.1.023009

# requirements and installation
Requires `CuPy` (https://cupy.dev/), which in turn requires the `CUDA Toolkit` (https://developer.nvidia.com/cuda-toolkit) and a compatable GPU (https://developer.nvidia.com/cuda-gpus). See the `CuPy` installation guide (https://docs.cupy.dev/en/stable/install.html) for further information.

After installing these prerequisites, install `cubewalkers` via
```
pip install git+https://github.com/jcrozum/cubewalkers
```
Note that this `pip` command ***WILL NOT*** install the `CuPy` and `CUDA Toolkit` dependencies automatically. These are hardware-specific and must be installed manually.

# documentation
See the cubewalkers documentation at [https://jcrozum.github.io/cubewalkers/](https://jcrozum.github.io/cubewalkers/) for a complete reference of available functions.

# testing
CI runs CPU-only tests. Tests that fake CuPy/GPU behavior are marked `@pytest.mark.mock`; GPU simulation tests are marked `@pytest.mark.gpu`.

```bash
# CPU tests + coverage (includes mocks; used in CI)
pytest -m "not gpu" --cov=cubewalkers --cov-report=term-missing

# Coverage of real paths only (no mock-based tests)
pytest -m "not mock" --cov=cubewalkers --cov-report=term-missing

# Full suite on a CUDA machine (GPU + non-mock CPU)
pytest
```

# basic usage
In-depth guides to using `cubewalkers` are available in the [Examples and Tutorials](https://github.com/jcrozum/cubewalkers/tree/main/Examples%20and%20Tutorials) directory. In addition, [this repository](https://github.com/kyuhyongpark/cubewalkers-analysis) showcases a real-world application of `cubewalkers`.
For a quick overview of syntax, a short example is shown below:
```python
import cubewalkers as cw

# Define the rules. Various formats are accepted . . .
rules = '''
X,  !X
Y,  X & !Z
Z,  Y'''

# For example, these two versions of `rules` are equivalent.
rules = '''
X* = !X
Y* = X and not Z
Z* = Y'''

# Alternatively, rules can be imported from a text file by converting to a string, e.g.,
# with open('/path/to/rule/file.bnet') as f:
#  rules = f.read()

# Convert the `rules` string into a `cubewalkers` model
model = cw.Model(rules)

# Specify the default number of time steps and walkers (independent simulations)
model.n_time_steps = 25
model.n_walkers = 5

# Simulate the model ensemble (synchronous update is the default)
model.simulate_ensemble()

# The simulation results are stored in `model.trajectories` as a
# `n_time_steps` x `n_variables` x `n_walkers` array of node values at
# each timestep for each node and walker
print(model.trajectories)

# Simulate again, but this time,
# 1) only keep the last 10 time steps
# 2) only track the average values of nodes in the ensemble
# 3) use asynchronous update
# Points 1) and 2) are useful for memory efficiency in large simulations.
model.simulate_ensemble(
  T_window=10,
  averages_only=True,
  maskfunction=cw.update_schemes.asynchronous)

# The `model.trajectories` variable is overwritten. It now contains
# a `T_window` x `n_variables` array of averaged node values at each timestep
# for each node, averaged across `n_walkers` simulations.
print(model.trajectories)

# Runtime forced clamps (0/1) reuse one compiled kernel across many interventions.
# Prefer this over Model(..., experiment=...) when sweeping clamp sets: baking an
# Experiment into the kernel forces an NVRTC recompile for every unique condition.
model.simulate_ensemble(clamps={"X": 1, "Y": 0})
model.simulate_ensemble(clamp_intervals=[("X", 0, 10, 1), ("Y", 5, float("inf"), 0)])
```
In addition to the basic simulation options shown above, `cubewalkers` supports probabilistic Boolean networks (noisy dynamics), control interventions, and estimation of various dynamical quantities.

## Runtime clamps vs compile-time Experiment

- **Runtime clamps** (`clamps=` / `clamp_intervals=` on `simulate_ensemble`): forced constant `0`/`1` node controls applied as kernel arguments. Compile the network once; change interventions without NVRTC. Also works for LUT models.
- **Compile-time `Experiment`**: still required for edgetic control (`Parent-->Node`), unforced `Node*` overrides, and non-constant rule substitutions. These rewrite CUDA source at `Model` construction.
