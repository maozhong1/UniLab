# SuperMimic on multiple Intel Arc Pro B70 GPUs (data parallel)

Status: working prototype. Measured on one host with 4x Arc Pro B70, a 16-core Xeon w5-3435X
(32 threads) and the `h2_supermimic/mujoco_xpu_full` task. Numbers are short-run throughput
(iterations 100-200 of a fresh run), not convergence results.

## 1. How multi-GPU training works

`training.devices=[0,1,...]` turns `scripts/train_supermimic.py` into a data-parallel launcher:

- one **rank** = one full process = one B70 + its own MuJoCo environments + its own replay buffer;
- all ranks start from rank 0's initial weights (broadcast);
- after every `backward()` the gradients are **averaged across ranks** (all-reduce, before gradient
  clipping), so all ranks stay bitwise identical; Adam state evolves identically on every rank;
- only rank 0 logs and saves checkpoints;
- effective batch = `ranks x algo.supermimic.world_model.batch_size` (each rank keeps its own batch);
  the number of updates per iteration stays `updates_per_env_step` (0.4) per rank.

Data collection (MuJoCo) stays on the CPU, so CPU cores are split between ranks: by default
`resolve_collector_cpu_ids` gives each rank an equal contiguous block. For a 4-rank run on this
machine we pass explicit per-rank lists that follow physical cores (a core and its hyper-thread
sibling `cpuN` / `cpuN+16` belong to the same rank, see the commands below).

`training.dp_collector_cpu_ids` only pins the MuJoCo **worker** threads. The main thread (policy
forward, buffer writes) and the learner thread (world-model / policy updates, kernel-launch bound
on XPU) are not pinned, so they get preempted by the busy workers. `training.dp_reserved_cpu_ids`
(one `[learner_cpu, main_cpu]` pair per rank, disjoint from every collector list) pins them to CPUs
that no worker uses; see section 4 and the measurements in section 5.

Supported backends (`training.dp_backend`):

| backend | stack | notes |
|---|---|---|
| `xccl` | torch >= 2.8 native XCCL (oneCCL bundled in the torch wheel) | **recommended**, needs torch 2.14 here |
| `ccl` | torch 2.7 + IPEX + `oneccl-bind-pt` | works, but slow, see section 2 |
| gloo (not in the repo) | torch 2.7, host-staged copies (device -> CPU -> all-reduce -> device) | experimental prototype used only for the comparison in section 5; it needs one visible card per rank |

## 2. Why torch 2.7 was not good enough

The repository pins `torch==2.7.0+xpu`. On that stack multi-XPU needed several workarounds:

- torch 2.7 has no native XCCL. oneCCL comes from the separate `oneccl-bind-pt` + IPEX 2.7.10 and
  must be pinned to `oneccl==2021.14.1` (newer oneCCL needs a newer libsycl than torch 2.7 ships);
  IPEX has to be imported before any device work, and ranks must be started with `mpirun`.
- Triton-XPU 3.3 (`pytorch-triton-xpu`) hardcodes device 0 (`XPUUtils.current_device = 0`): `torch.compile` on any card
  with index != 0 fails with `UR_RESULT_ERROR_DEVICE_LOST`. a per-thread workaround existed only in
  a local prototype and is not part of the repository.
- oneCCL does not work when each rank sees only its own card; with all cards visible and 2 ranks
  it works but is slow: **about 153 ms per all-reduce** (31 collectives per update, 35 MB gradient
  tensors), versus 7.8 ms for the same size in an isolated micro-probe. Restricting each rank to 4
  physical cores did not change this, so it is not CPU starvation of the oneCCL progress thread.
- `gloo` works with isolated cards but copies through host memory (about 11 ms per collective).

With torch 2.14.1+xpu all of this goes away (`triton-xpu 3.8` reads the current device from torch
per thread via `_xpu_getDevice()`, so the device-0 hardcode is gone there; verified in `triton/backends/intel/driver.py`, not yet by a dedicated test): native `xccl` backend, oneCCL / SYCL runtime versions
matched by the wheel's own dependencies, `triton-xpu 3.8`, no IPEX, no `mpirun` requirement for the
backend itself (UniLab still uses its `mpirun` launcher to start ranks).

## 3. Enable steps

### 3.1 Environment (do not touch the single-card `.venv`)

```bash
# 1. separate venv; base packages copied from the working .venv, without torch/intel packages
uv venv --python 3.12 /tmp/venv214
uv pip freeze --python .venv/bin/python \
  | grep -viE "^(torch|triton|pytorch-triton|intel|oneccl|impi|dpcpp|onemkl|mkl|tbb|tcmlib|umf|nvidia|-e |unilab)" \
  > /tmp/req_base.txt
uv pip install --python /tmp/venv214/bin/python --no-deps -r /tmp/req_base.txt

# 2. torch 2.14.1 XPU (pulls oneccl 2022.1.1, impi-rt, intel-sycl-rt 2026.1, triton-xpu 3.8)
uv pip install --python /tmp/venv214/bin/python \
  --index-strategy unsafe-best-match \
  --index-url https://download.pytorch.org/whl/xpu \
  --extra-index-url https://pypi.org/simple "torch==2.14.1+xpu"
```

Smoke check (read-only):

```bash
LD_LIBRARY_PATH=/tmp/venv214/lib /tmp/venv214/bin/python -c \
  "import torch, torch.distributed as d; print(torch.__version__, torch.xpu.device_count(), d.is_xccl_available())"
```

Always export `LD_LIBRARY_PATH=<venv>/lib`; otherwise oneCCL cannot load its plugin and the process
dies with SIGFPE during `init_process_group`.

### 3.2 Before you start

- Make sure the target cards are idle (`xpu-smi stats -d <i>` should show ~41 MiB used). Other users
  may be running on the same GPUs.
- Each rank holds roughly 10-16 GB of device memory at 4096 envs / batch 2048, and about 50 GB of
  host RAM.
- Stop runs with `SIGTERM` to the process group; avoid `kill -9` / `os._exit` in probes (on this
  host they coincided with Xe engine resets in `dmesg`).

## 4. Training commands

Run from the repository root. `ZE_AFFINITY_MASK` selects the physical cards that the run may see
(all of them stay visible to every rank for `xccl`).

### 2 cards (xe0, xe1)

```bash
export ZE_AFFINITY_MASK=0,1 VIRTUAL_ENV=/tmp/venv214 PATH=/tmp/venv214/bin:$PATH \
       LD_LIBRARY_PATH=/tmp/venv214/lib PYTHONPATH=$PWD/src
/tmp/venv214/bin/python scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu_full \
  'training.devices=[0,1]' training.dp_backend=xccl training.log_dir=/tmp/sm_dp01_x
```

### 4 cards (xe0 - xe3), per-rank physical-core CPU lists

```bash
export ZE_AFFINITY_MASK=0,1,2,3 VIRTUAL_ENV=/tmp/venv214 PATH=/tmp/venv214/bin:$PATH \
       LD_LIBRARY_PATH=/tmp/venv214/lib PYTHONPATH=$PWD/src
/tmp/venv214/bin/python scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu_full \
  'training.devices=[0,1,2,3]' training.dp_backend=xccl training.log_dir=/tmp/sm_dp0123_x \
  'training.dp_collector_cpu_ids=[[0,1,2,3,16,17,18,19],[4,5,6,7,20,21,22,23],[8,9,10,11,24,25,26,27],[12,13,14,15,28,29,30,31]]'
```

### 4 cards with reserved learner / main-thread CPUs (fastest measured)

Each rank gets 4 physical cores (`cpuN` and its hyper-thread `cpuN+16`): three for the collector
workers, the fourth physical core is reserved: its first hyper-thread for the learner thread, its second for
the main thread (pairs `[3,19]`, `[7,23]`, `[11,27]`, `[15,31]` below).

```bash
/tmp/venv214/bin/python scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu_full \
  'training.devices=[0,1,2,3]' training.dp_backend=xccl training.log_dir=/tmp/sm_dp0123_r \
  'training.dp_collector_cpu_ids=[[0,1,2,16,17,18],[4,5,6,20,21,22],[8,9,10,24,25,26],[12,13,14,28,29,30]]' \
  'training.dp_reserved_cpu_ids=[[3,19],[7,23],[11,27],[15,31]]' \
  algo.num_envs=2048 algo.supermimic.wm_trainer.batch_size=1024
```

(`[learner_cpu, main_cpu]` per rank; same environment variables as above.)

For quick throughput tests append
`algo.supermimic.schedule.total_iterations=1500 algo.supermimic.schedule.checkpoint_interval=1000000`.

## 5. Performance (steady state, iterations 100-200)

Per rank: 4096 envs, `batch_size` 2048, `pipeline: true`. `t sim/wm/pi` are seconds accumulated per
50 iterations: `sim` = CPU data collection + policy forward, `wm` = world-model updates, `pi` = policy
and critic updates (learner thread). `dp-sync` = time spent in gradient collectives (per 620 calls =
31 collectives x 20 updates).

| setup | torch | backend | it/s | t sim / wm / pi (s) | dp-sync per call | total envs | env-steps/s (envs x it/s) |
|---|---|---|---|---|---|---|---|
| 1 card | 2.7 | - | 3.01 | 8.3 / 7.7 / 8.5 | - | 4096 | ~12.3k |
| 2 cards | 2.7 | gloo | 1.90 | 10.0 / 15.4 / 10.4 | 11 ms | 8192 | ~15.6k |
| 2 cards | 2.7 | oneCCL | 0.45 | 14.0 / 88.5 / 22.7 | 153 ms | 8192 | ~3.7k |
| 2 cards | 2.14 | xccl | 2.24 | 10.3 / 11.3 / 10.7 | ~2.5 ms | 8192 | ~18.3k |
| 4 cards | 2.14 | xccl | 1.75 | 15.5 / 16.4 / 11.5 | ~6-10 ms | 16384 | ~28.7k |
| 4 cards, 4096 envs + batch 2048 per rank, reserved learner/main CPUs | 2.14 | xccl | 2.26 | 19.5 / 7.3 / 12.9 | ~2-3 ms | 16384 | ~37.0k |
| 4 cards, **2048 envs + batch 1024 per rank**, reserved learner/main CPUs | 2.14 | xccl | **2.75** | 10.9 / 6.8 / 11.2 | ~2 ms | 8192 | ~22.5k |
| 4 cards, 1024 envs + batch 512 per rank (speed-only, same totals as 1 card) | 2.14 | xccl | 2.4 | 4.8 / 8.9 / 11.4 | ~4-5 ms | 4096 | ~9.9k |

Notes:

- The 1-card, 2-card gloo and 2-card oneCCL rows were measured on torch 2.7; the 2- and 4-card xccl
  rows on torch 2.14.1. The single card has not been re-measured on 2.14.
- `it/s` falls with more ranks because each rank's CPU cores, host memory bandwidth and PCIe are
  shared (`sim` grows from 8.3 s to 15.5 s with 4 ranks at 4 physical cores each), but every
  iteration processes `ranks x 4096` environment steps, so env-step throughput still grows
  (~2.3x for 4 cards).
- Each rank performs `0.4 x it/s` updates per second, so the 4-card run does ~58% of the single-card
  model updates per wall-clock second while consuming 4x the samples and averaging 4x the batch.
  Whether this converges faster has not been measured yet.
- **Speed-only comparison (apples to apples with the single card).** To keep total envs (4096),
  effective world-model batch (2048) and effective policy batch (4096) equal to the single-card
  run, each of the 4 ranks uses `algo.num_envs=1024`, `algo.supermimic.wm_trainer.batch_size=512`
  and `algo.supermimic.policy_trainer.batch_size=1024` (updates per iteration stay 0.4). Result:
  `sim` drops from 8.3 s to 4.8 s, but `wm` (8.9 s) and `pi` (11.4 s) do not shrink: the learner is
  kernel-launch bound, so a 4x smaller batch is not faster, and each update additionally pays for
  31 collectives and for waiting on the slowest rank. The 4-card run therefore reaches ~2.4 it/s,
  about 20% *slower* than one card (3.01 it/s); it was still creeping up over the three measured
  windows (2.10 -> 2.35 -> 2.43 it/s), so treat 2.4 as approximate. Data parallelism only pays off
  here when it is used to consume more data / a larger batch per wall-clock second, not to speed up
  the same training.
- **Reserved CPUs.** The default 4-card run is learner bound and its `wm` time doubles (7.7 s to
  16.4 s) because the unpinned learner thread competes with 32 pinned collector workers on 32
  logical CPUs. Reserving one physical core per rank for the learner and main threads brings `wm`
  back to ~7 s and raises the 4096-env/rank run from 1.75 to 2.26 it/s; with 2048 envs per rank
  (world-model batch 1024, i.e. effective 4096; policy batch left at 4096 per rank) the collector
  is no longer a bottleneck either and the run reaches 2.75 it/s, 91% of the single card while
  using 2x the environments.
- The first 50-iteration window contains `torch.compile` warm-up and is not representative.

## 6. Known limits

- Only SuperMimic is wired up; the PPO/Sonic trainer (`train_rsl_rl.py`) has no multi-XPU path yet.
- The repository pin (`torch==2.7.0` in `pyproject.toml`) is unchanged; torch 2.14 lives in a
  separate venv. Single-card training and other tasks were not re-validated on torch 2.14.
- Convergence comparison (equal wall-clock and equal env samples) against the single-card run is
  still to be done.
