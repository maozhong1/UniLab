"""SuperMimic training entrypoint (assembly only): Hydra -> registry env -> SuperMimicRunner.

Usage:
    uv run scripts/train_supermimic.py                                    # H2, full data, CUDA/XPU/CPU auto
    uv run scripts/train_supermimic.py task=h2_supermimic/mujoco_cpu_smoke
    uv run scripts/train_supermimic.py algo.num_envs=1024 training.device=cuda:0
    uv run scripts/train_supermimic.py algo.resume=logs/supermimic/H2SuperMimic/<run>/ckpt_latest.pt
    uv run --no-sync scripts/train_supermimic.py task=h2_supermimic/mujoco_xpu 'training.devices=[0,1]'
        # multi-XPU data parallel (oneCCL, `make sync-xpu-ccl`): one rank per device, each with
        # its own `algo.num_envs` envs and replay buffer; gradients averaged every optimizer step.
"""

import datetime
import os
import sys
from pathlib import Path
from typing import Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

ROOT_DIR = Path(__file__).parent.parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from unilab.algos.torch.supermimic import SuperMimicCfg, SuperMimicRunner
from unilab.base.registry import apply_cfg_overrides
from unilab.ipc.dp_launcher import (
    UNILAB_DP_LOG_DIR,
    current_mpi_rank,
    current_mpi_world_size,
    launch_mpirun_workers,
    resolve_collector_cpu_ids,
    resolve_dp_rendezvous_path,
    resolve_dp_topology,
    resolve_reserved_cpu_ids,
)
from unilab.ipc.dp_sync import DpParameterSync
from unilab.training import create_env, ensure_registries, get_log_root


def resolve_device(cfg: DictConfig) -> str:
    if cfg.training.device:
        return str(cfg.training.device)
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def algo_cfg(cfg: DictConfig) -> SuperMimicCfg:
    out = SuperMimicCfg()
    apply_cfg_overrides(
        out, cast(dict[str, Any], OmegaConf.to_container(cfg.algo.supermimic, resolve=True))
    )
    return out


@hydra.main(version_base="1.3", config_path="../conf/supermimic", config_name="config")
def main(cfg: DictConfig) -> None:
    devices = resolve_dp_topology(OmegaConf.select(cfg, "training.devices", default=None))
    rank, world_size = current_mpi_rank(), current_mpi_world_size()
    if devices is not None and ":" in str(cfg.training.device or ""):
        raise ValueError("training.device pins one card; use training.devices for the card list")
    if devices is not None and world_size > 1 and len(devices) != world_size:
        raise ValueError(f"training.devices has {len(devices)} entries but PMI_SIZE={world_size}")

    ensure_registries()
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_root = Path(cfg.training.log_dir) if cfg.training.log_dir else get_log_root(ROOT_DIR, cfg)
    log_dir = log_root / str(cfg.training.task_name) / f"{timestamp}_{cfg.training.sim_backend}"
    dp_backend = str(OmegaConf.select(cfg, "training.dp_backend", default="ccl"))
    if dp_backend not in ("ccl", "xccl"):
        raise ValueError(f"training.dp_backend must be 'ccl' or 'xccl', got {dp_backend!r}")
    if devices is not None and len(devices) > 1 and world_size == 1:
        # Parent: only composes config and hands over to mpirun; workers rebuild everything.
        launch_mpirun_workers(
            devices, script_path=Path(__file__), argv=sys.argv[1:], log_dir=str(log_dir)
        )
        return
    if world_size > 1:  # worker: every rank must share the parent's run directory
        shared = os.environ.get(UNILAB_DP_LOG_DIR)
        if shared is None:
            raise ValueError(f"{UNILAB_DP_LOG_DIR} must be set for data-parallel workers")
        log_dir = Path(shared)
        assert devices is not None
        device = f"xpu:{devices[rank]}"
    else:
        device = f"xpu:{devices[0]}" if devices is not None else resolve_device(cfg)

    env_override = (
        cast(dict[str, Any], OmegaConf.to_container(cfg.env, resolve=True)) if cfg.env else {}
    )
    env_override.setdefault("seed", int(cfg.algo.supermimic.seed) + rank)
    dp_sync = None
    reserved_cpu_ids = None
    if world_size > 1:
        # Each rank's MuJoCo pool owns a disjoint CPU block instead of all ranks oversubscribing.
        cpu_ids = resolve_collector_cpu_ids(
            world_size,
            rank,
            os.cpu_count() or world_size,
            OmegaConf.select(cfg, "training.dp_collector_cpu_ids", default=None),
        )
        env_override.setdefault("cpu_ids", cpu_ids)
        reserved_cpu_ids = resolve_reserved_cpu_ids(
            world_size,
            rank,
            OmegaConf.select(cfg, "training.dp_reserved_cpu_ids", default=None),
            collector_cpu_ids=cpu_ids,
        )
        dp_sync = DpParameterSync(
            world_size=world_size,
            rank=rank,
            rendezvous_path=resolve_dp_rendezvous_path(str(log_dir), rank=rank),
            backend=dp_backend,
            device=device,
        )
    env = create_env(cfg, num_envs=int(cfg.algo.num_envs), env_cfg_override=env_override)
    runner = SuperMimicRunner(
        env,
        algo_cfg(cfg),
        device,
        log_dir,
        resume=cfg.algo.resume,
        dp_sync=dp_sync,
        reserved_cpu_ids=reserved_cpu_ids,
    )
    runner.run()


if __name__ == "__main__":
    main()
