# SuperMimic (world model + BPTT) on Unitree H2 in UniLab

Validation port of the SuperMimic reference implementation
(`SuperMimic-Reproduced`, mjlab / MuJoCo Warp) to UniLab, for the fixed-head 29-DoF H2
(`src/unilab/assets/robots/h2/h2.xml`, identical to SuperMimic's H2 asset).

## Layout

| Part | Location |
|---|---|
| Env `H2SuperMimic` (mujoco backend) | `src/unilab/envs/motion_tracking/h2/supermimic.py` |
| Reference library + return-based reset sampler (NumPy) | `src/unilab/envs/motion_tracking/h2/supermimic_library.py` |
| Scene with SuperMimic solver settings (pyramidal cone, impratio 1, 10/20 iterations) | `src/unilab/assets/robots/h2/scene_flat_supermimic.xml` |
| Algorithm (torch): FK, state spec, world model, analytic heads, replay, imagination, trainers, runner | `src/unilab/algos/torch/supermimic/` |
| Training entry (Hydra root `conf/supermimic`) | `scripts/train_supermimic.py` |
| Detached XPU training launcher (nohup) | `scripts/supermimic/train_h2_xpu_nohup.sh` |
| Task configs (Hydra) | `conf/supermimic/task/h2_supermimic/{mujoco,mujoco_xpu,mujoco_xpu_full,mujoco_xpu_continue100k,...}.yaml` |
| Data pipeline (G1 CSV selection, G1 -> H2 retarget) | `scripts/motion/{select_g1_csv_for_h2,g1_csv_to_h2_npz2}.py` |
| Benchmark (checkpoint or ONNX) / ONNX export | `scripts/supermimic/{eval_benchmark,export_onnx}.py` |
| Rollout recording / offscreen video rendering | `scripts/supermimic/{record_rollout,render_rollout}.py` |
| Tests | `tests/algos/test_supermimic.py` |

The env reproduces the SuperMimic mjlab env: obs 930 (10 x 93, term-major history), goal 680
(10 x 68), state 71, context xi 33, action `q0 + (a + eps) * 0.25 * effort / kp - encoder_bias`,
BeyondMimic reward x dt, pelvis height / tilt terminations, clip end and 10 s as truncations,
reference-state init with pose / velocity / joint noise, mjlab target-frame timing (reset to `f`
-> target `f + 1`), and the one-substep-stale body kinematics mjlab's reward / terminations see.

## Run

```bash
# Intel XPU (torch 2.7.0+xpu): install once with `make sync-xpu`, then always `uv run --no-sync`.
# Profile: 4096 envs, bf16 MLP matmuls, torch.compile, same data / schedule as the reference H2 run.
uv run --no-sync scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu        # 5.4k-clip set, 50k iterations
uv run --no-sync scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu_full   # 65.5k-clip full set, 250k iterations

# Benchmark (eval protocol: no noise / DR, friction 1, start at the first frame).
# --sample N picks N random clips (seed 0); --clip-list FILE (one npz stem per line) fixes the set,
# so different checkpoints are compared on the same clips. --onnx <file> instead of --checkpoint.
uv run --no-sync scripts/supermimic/eval_benchmark.py --checkpoint logs/supermimic/H2SuperMimic/<run>/ckpt_latest.pt \
    --npz-dir <npz_dir> [--npz-dir <npz_dir2>] --sample 400 --out eval.json
uv run --no-sync scripts/supermimic/export_onnx.py --checkpoint logs/supermimic/H2SuperMimic/<run>/ckpt_latest.pt
```

### Background training

The launcher detaches the run from the terminal session with `setsid nohup`, so SSH / VSCode
disconnects or closing the terminal do not stop it. The log goes to
`logs/supermimic/train_h2_xpu_<time>.log`, the PID to `logs/supermimic/train_h2_xpu.pid`.

```bash
cd ~/work/UniLab
scripts/supermimic/train_h2_xpu_nohup.sh                                                  # 5.4k-clip set: 50k iterations
scripts/supermimic/train_h2_xpu_nohup.sh algo.supermimic.schedule.total_iterations=10000  # shorter first run

tail -f logs/supermimic/train_h2_xpu_*.log | grep -v RuntimeWarning   # progress (also after reconnecting)
tensorboard --logdir logs/supermimic/H2SuperMimic                      # curves
kill $(cat logs/supermimic/train_h2_xpu.pid)                            # stop
scripts/supermimic/train_h2_xpu_nohup.sh algo.resume=logs/supermimic/H2SuperMimic/<run>/ckpt_latest.pt  # resume
scripts/supermimic/train_h2_xpu_nohup.sh task=h2_supermimic/mujoco_xpu_full                             # 65.5k-clip full set, 250k iterations
```

### Resume and continue training

`algo.resume=<ckpt>` restores the world model, policy, critic, their Adam states, the
reset-sampler statistics and the iteration counter. The replay buffer is not saved; it is
refilled from the resumed iteration on, and no update runs during the first
`schedule.warmup_iterations` iterations (40 by default).

* **Resume an interrupted run**: same task, `algo.resume=.../ckpt_latest.pt` (see above). The LR
  follows the original cosine schedule, which is indexed by the absolute iteration.
* **Continue a finished run** (e.g. 50k -> 100k): use a fine-tune task. Raising only
  `total_iterations` would stretch the cosine schedule and make the LR jump from its 3% floor to
  ~30% in one step. `h2_supermimic/mujoco_xpu_continue100k` instead refills the replay buffer
  for 1000 data-only iterations, ramps the LR from 3% to 25% of the base LR over 2000 iterations,
  decays it by cosine back to 3% (~89.7k) and keeps it there until 100k:

```bash
# A task=... argument replaces the launcher's default task.
scripts/supermimic/train_h2_xpu_nohup.sh task=h2_supermimic/mujoco_xpu_continue100k \
    algo.resume=logs/supermimic/H2SuperMimic/<run>/ckpt_0050000.pt
```

| Key | Meaning |
|---|---|
| `algo.supermimic.schedule.lr_restart_iteration` | iteration where the LR warm restart starts (normally the resume iteration) |
| `algo.supermimic.schedule.lr_restart_peak_ratio` | restart peak as a fraction of the base LR |
| `algo.supermimic.schedule.lr_restart_warmup_iterations` | linear ramp length, counted from the first update after the restart |
| `algo.supermimic.schedule.warmup_iterations` | data-only iterations after (re)start; use ~1000 when resuming, so the WM is not fitted on a near-empty buffer |

The console line prints the current LR (`lr ...`). During the high-LR part of a restart the
benchmark dips (about -0.02 around the peak) and recovers once the LR decays; judge a restart
by the checkpoints after the decay, not in the middle of it.

### Action-delay training (optional, off by default)

Randomised actuation delay as in SONIC: one 20 ms control step contains 4 physics sub-steps of 5 ms. Each env draws an integer d per episode (the range covers 5-20 ms, i.e. 1-4 sub-steps); in every control step the first d sub-steps still apply the **previous** PD target and only then switch to the new one.

- Action side only; the maximum delay is one control step (20 ms), fixed within an episode (no per-step jitter). There is no observation delay, only the existing noise.
- The delay is not part of the world-model context `xi`, so `xi_dim`, the checkpoint format and the exported ONNX are unchanged.
- When enabled, a control step runs 4 x `backend.step(ctrl, 1)` instead of one `backend.step(ctrl, 4)`; the simulation is slower (not benchmarked).
- Config: `env.action_delay.{enabled, delay_ms_range}`, default `enabled=false`. `env` is a plain dict, so add the key with `+` on the command line:

```bash
scripts/supermimic/train_h2_xpu_nohup.sh task=h2_supermimic/mujoco_xpu_full \
    algo.supermimic.schedule.total_iterations=200000 +env.action_delay.enabled=true
```

For evaluation use `--action-delay` (random 5-20 ms) or `--delay-ms <ms>` (fixed, 0 disables):

```bash
uv run --no-sync scripts/supermimic/eval_benchmark.py --checkpoint <ckpt> --npz-dir $NPZ --sample 200 --delay-ms 20
```

**Evaluation** (full dataset, both checkpoints at 180 000 iterations; 200 random clips, eval protocol without noise / DR; mean normalised return, 0 falls):

| eval delay | trained without delay | trained with delay | difference (with - without, 95% CI) |
|---|---|---|---|
| 0 ms | 0.9369 | 0.9128 | -0.0241 +-0.0035 |
| 5 ms | 0.9353 | 0.9137 | -0.0216 +-0.0032 |
| 10 ms | 0.9303 | 0.9122 | -0.0181 +-0.0032 |
| 15 ms | 0.9259 | 0.9091 | -0.0167 +-0.0030 |
| 20 ms | 0.9193 | 0.9035 | -0.0158 +-0.0032 |

- Sensitivity: the delay-trained policy loses 0.0092 from 0 to 20 ms versus 0.0175 for the other (about half); its worst clip at 20 ms is 0.673 versus 0.575.
- However it scores lower on average at every delay (about -0.016 to -0.024), so within 5-20 ms it does not pay off; hence **off by default**.
- World-model error is also higher (nse1 about 0.031 near 180k iterations versus 0.0054 without delay), since the world model cannot see d and learns the average dynamics. Adding d to `xi` has not been tried.
- These are idealised integer-sub-step delays in simulation; real actuator lag and observation delay are not modelled.

### Record and render rollouts

`record_rollout.py` plays each clip once under the benchmark protocol (checkpoint or ONNX) and
stores per-step robot and reference `qpos`; `render_rollout.py` renders them offscreen to one mp4
per clip (solid robot = policy, translucent blue ghost = reference; label = clip name, normalised
return, time) and can concatenate them. Rendering runs on the CPU (`MUJOCO_GL=osmesa`, the
default; EGL does not initialise on the XPU box), so it does not compete with training on the iGPU.

```bash
NPZ=~/work/sonic_vla_infer/GR00T-WholeBodyControl-ov/gear_sonic_deploy/h2/npz_new   # 8 showcase clips
uv run --no-sync scripts/supermimic/record_rollout.py \
    --checkpoint logs/supermimic/H2SuperMimic/<run>/ckpt_0100000.pt --npz-dir $NPZ \
    --out media/h2_rollouts.npz                       # or --onnx <file>; --clips <stem> ... to pick clips
MUJOCO_GL=osmesa uv run --no-sync scripts/supermimic/render_rollout.py \
    --traj media/h2_rollouts.npz --out-dir media/h2_out --tag "ckpt 100000" --concat media/h2_all.mp4
```

Render options: `--seconds N` (trim each clip), `--clips <stem> ...`, `--distance` (3.2),
`--azimuth` (140), `--elevation` (-14), `--width/--height` (1280x720), `--fps` (25), `--no-ghost`.
The ghost is drawn at the reference's world pose, so an offset between robot and ghost shows the
accumulated root drift. Two policies side by side (same clips, rendered into two folders):

```bash
mkdir -p media/sbs; for f in media/a/*.mp4; do n=$(basename $f); ffmpeg -y -loglevel error -i media/a/$n -i media/b/$n \
  -filter_complex "[0:v]scale=960:540[a];[1:v]scale=960:540[b];[a][b]hstack=inputs=2" \
  -c:v libx264 -pix_fmt yuv420p -crf 20 media/sbs/$n; done
```

### Data

**5.4k-clip set** (`mujoco`, `mujoco_xpu`): 5.4k H2 clips (33 bodies in MuJoCo order, 50 fps), mainly
basic locomotion and manipulation motions. `env.motion_dirs` in the task YAML lists the NPZ
directories (the paths there are examples).

**65.5k-clip full set** (`mujoco_xpu_full`): 65.5k retargeted NPZ, trained for 250k iterations. The
pipeline is G1 BONES-SEED CSV -> clip selection -> G1 -> H2 IK retarget -> NPZ. The two scripts are
on the `enable_sonic_h2_29dof` branch (not yet on this branch); directories below are examples.

1. **Select** (`select_g1_csv_for_h2.py`): from the ~142k G1 CSVs, drops terrain / furniture / prop /
   crawl / acrobatic names, applies kinematic gates (pelvis height, torso tilt, root / joint speed,
   clip length; more permissive for dance / jump / kneel), removes pure emotes, and caps clips per
   motion (`--max_per_motion`, default 500, mirrors included). `--link_dir` builds a flat symlink
   directory of the selection. Outputs `selected.txt`, `manifest.csv` (decision and reason per clip)
   and `summary.txt` into `--output_dir`.
2. **Retarget** (`g1_csv_to_h2_npz2.py`): task-space IK onto H2, one NPZ per CSV, plus a QC report
   (foot / hand error, self-penetration, joint velocity).

```bash
# 1. select (the stats pass is cached in --stats_cache)
uv run --no-sync scripts/motion/select_g1_csv_for_h2.py \
    --input ~/work/g1_csv --output_dir ~/work/g1_filter \
    --stats_cache ~/work/g1_filter/stats.csv \
    --link_dir ~/work/g1_csv_filtered --workers 8

# 2. retarget G1 -> H2 (detached, low priority)
mkdir -p ~/work/h2_g1_retarget
nohup setsid nice -n 10 uv run --no-sync scripts/motion/g1_csv_to_h2_npz2.py \
    --input ~/work/g1_csv_filtered \
    --output ~/work/h2_g1_retarget/npz \
    --ground_all --self_collision --arm_torso_frame --smooth_sigma 1.5 \
    --align_sole_center --foot_forward_extra 0.025 \
    --workers 20 --skip_existing \
    --report ~/work/h2_g1_retarget/report.csv \
    > ~/work/h2_g1_retarget/retarget.log 2>&1 < /dev/null &

# 3. train (mujoco_xpu_full.yaml: env.motion_dirs -> ~/work/h2_g1_retarget/npz)
scripts/supermimic/train_h2_xpu_nohup.sh task=h2_supermimic/mujoco_xpu_full
```

Spot-check a few clips with `scripts/motion/replay_npz.py` before a long run (feet on the floor in
stance, pelvis neither sinking nor floating). The task config keeps
`motion_exclude_keywords: [table, _box_]` as an extra name filter on top of the selection.

## Validation so far

* The reference SuperMimic `h2_mimic_full.onnx` (unchanged), trained with mjlab on an RTX 5090 (50k+
  clips, 200k iterations), evaluated in the UniLab env on 100 random clips of the 5.4k-clip set: mean
  normalised return 0.939, step-weighted 0.898, 0 falls. This checks obs / goal layout, action mapping,
  physics, reward, terminations and frame timing end to end. Use it as a ceiling, not as the baseline
  of a 50k-iteration run.
* Training results with UniLab on Intel XPU (bf16), benchmark protocol, 400 random clips (seed 0):

  | Policy | Training set | Eval set | Mean | Step-weighted | Falls |
  |---|---|---|---|---|---|
  | UniLab XPU, 50k iterations (`mujoco_xpu`) | 5.4k clips | 5.4k-clip set | 0.885 | 0.868 | 0 |
  | UniLab XPU, continued to 100k (`mujoco_xpu_continue100k`) | 5.4k clips | 5.4k-clip set | 0.906 | 0.889 | 0 |
  | UniLab B70, 250k iterations (`mujoco_xpu_full`) | 65.5k clips | 65.5k-clip full set | **0.940** | **0.939** | 0 |
  | mjlab RTX 5090 `h2_mimic_full.onnx` (200k iterations; ceiling) | 50k+ clips | 5.4k-clip set | 0.939 | 0.922 | 0 |

  The 5.4k rows and the ONNX row share one clip set. The full-set row is a different draw (400 clips
  of the 65.5k-clip set, 0.82 h of motion) and the reference README's 400-clip set is another one, so
  compare rows across clip sets with care.

  5.4k-clip set, 50k -> 100k: +0.022 per clip on average (333 of 400 clips better), train_ret
  0.742 -> 0.762, WM nse1 0.0071 -> 0.0063, imag_ret 2.666 -> 2.738. The weakest clips are fast
  dances (hiphop, vouge, slide; 0.56-0.66 at 100k), as in the reference. A fine-tune with fp32
  instead of bf16 MLP matmuls gave the same results as bf16, so bf16 is not a precision limit here.
* Sim throughput (12-core laptop CPU, mujoco backend): 4096 envs 0.118 s/step, 1024 envs
  0.035 s/step. The env simulates a collision-only copy of the scene
  (`strip_visual_meshes: true`: no visual meshes / skybox, collision meshes reduced to their
  convex-hull vertices; 187 MB -> 2 MB per env model, which the backend clones per env because
  of the friction / COM randomisation). Set it to false for rendering.
* Intel XPU (Core Ultra X7 358H iGPU, `mujoco_xpu` profile, 5.4k clips, 4096 envs, before optimization):0.65-0.71 it/s
  over a full run (sim 0.15 s, world-model update ~1.1 s, policy update ~2.1 s, 0.4 updates per
  iteration), about 21 h for 50k iterations; ~24 GB of the 30 GB system RAM in use (the iGPU shares
  it). With fp32 MLP matmuls: ~0.39 it/s. bf16 versus fp32 MLP matmuls on identical replay data:
  WM eval nse1 0.0810 vs 0.0813, nse8 0.165 vs 0.164, 2.7x faster.

### Full-set run (`mujoco_xpu_full`, Arc Pro B70, 4096 envs, batch 2048, bf16, pipeline)

65.5k clips, 250 000 iterations (99 984 updates, checkpoint every 10k), one uninterrupted run.

| Item | Value |
|---|---|
| Wall time | 23.0 h for 250k iterations |
| Throughput | ~3.0 it/s |
| Per-iteration time | ~0.33 s |
| Console timers `t sim/wm/pi` (per 50-iteration window, concurrent) | ~8.3 / 7.6 / 8.6 s |
| Memory | ~16 GB |
| Final train_ret | 0.789 (n = 1895 episodes) |
| Final WM eval | nse1 0.0053, nse8 ~0.008 |
| Final imag_ret / surv | 2.914 / 1.000 |
| Final lr | 6.0e-6 |

Evaluation of `ckpt_0250000.pt` (`eval_benchmark.py --sample 400`, seed 0): mean normalised return
0.940, step-weighted 0.939, 0 falls (see the table above). The weakest of the 400 clips are fast
gangnam / hip-hop dances (0.73-0.79), `kneeling_stop` (0.734) and jog-with-turn clips (0.77-0.79). On
18 hand-picked showcase clips (dances, jumps, walking, household motions) all clips completed with a
mean return of ~0.90; the lowest were frog_jump 0.767, charleston_walk 0.791, latino_kick 0.816 and
one_leg_jumping 0.819.

### XPU throughput notes (Arc Pro B70, 8192 envs, bf16, Xeon w5-3435X)

The updates are bound by CPU-side kernel launches (~25 us per Triton launch on XPU), not by GPU
FLOPs: update time was flat from batch 1024 to 2048. Changes, measured on the same data
(400 iterations, `mujoco_xpu`, 8192 envs): 0.84 it/s -> 1.70 it/s (sequential) -> 2.41 it/s
(`pipeline`). With 4096 envs the optimized run reaches ~2.98 it/s (about 10 GB of VRAM).

* `kinematics.py`: FK no longer compares the pybind `mjtJoint` enum inside the body loop (it made
  `torch.compile` graph-break ~200 times per step) and runs one batched step per tree depth
  instead of one per body.
* `imagination.py`: policy forward, history update and sensor noise are compiled together with the
  world-model step; goal windows, root-error features and survival are computed for all steps at
  once. `runner.py` enables inductor `combo_kernels` on XPU (launches per step 574 -> 182).
* `replay_buffer.py`: the window / start sampling mask is built once per buffer state instead of
  once per batch (it scanned all 8192 x 1000 rows ten times per update).
* `schedule.pipeline: true` (on in `mujoco_xpu`): updates run in a learner thread while the main
  thread simulates, so the CPU simulation overlaps the GPU updates. Collection acts with a policy
  at most `schedule.pipeline_lag` (1) updates old; the update-to-data ratio is unchanged. The
  console `t sim/wm/pi` timers are then concurrent, not additive. Set `pipeline=false` to get the
  strictly sequential loop back.

### Platform comparison (Panther Lake iGPU, Arc Pro B70, RTX 5090)

Batch 2048, UTD 0.4, H = 32 for all columns. Panther Lake is the unoptimized baseline; the B70 runs
include the optimizations above. The 5090 column is the GR2 run from `GR2_TRAINING_README.md` of
SuperMimic-Reproduced (mjlab / MuJoCo Warp, GPU simulation, 51.7k clips); the two XPU columns run
H2 with MuJoCo on the CPU and 5.4k clips, so this is not a like-for-like comparison.

| | Panther Lake iGPU | Arc Pro B70, 4096 envs | Arc Pro B70, 8192 envs | RTX 5090, 4096 envs |
|---|---|---|---|---|
| Simulation step | 0.15 s (12-core CPU) | 0.15 s (32-thread Xeon, overlapped) | 0.25 s (0.33 s overlapped) | on GPU, not split out |
| World-model update | ~1.1 s | ~0.39 s | ~0.40 s (was ~0.50) | n/a |
| Policy + critic update | ~2.1 s | ~0.44 s | ~0.45 s (was ~1.87) | n/a |
| Throughput | 0.65-0.71 it/s | 2.98 it/s | 2.41 it/s (was 0.84) | ~4.4 it/s |
| Env steps / s | ~2.8 k | ~12.2 k | ~19.7 k (was 6.9 k) | ~18.0 k |
| 50k iterations | ~21 h | ~4.7 h | ~5.8 h | ~3.2 h |
| Memory | ~24 of 30 GB (shared) | ~10 GB VRAM | ~12 GB VRAM (before opt.) | 17.7 GB VRAM |

At 4096 envs the B70 is ~4.4x Panther Lake and ~68% of the 5090 in it/s; 8192 envs trade it/s for
~60% more env steps/s. 50k-iteration times for the B70 and the 5090 are extrapolated from it/s (the
5090 run took 14.8 h for 200k iterations).

bf16 vs fp32 MLP matmuls (measured on Panther Lake, 4096 envs, same replay data): updates 2.7x faster and end-to-end
~0.65-0.71 vs ~0.39 it/s (~1.7x), with no loss of accuracy (WM eval nse1 0.0810 vs 0.0813, nse8 0.165 vs 0.164; an fp32 fine-tune
matched the bf16 results). The fp32 run was not repeated on the B70, so its bf16 gain there is not measured.
