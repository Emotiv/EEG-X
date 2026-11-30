"""Select and monitor a training GPU without changing other workloads."""

import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import subprocess
import time


class GpuBusy(RuntimeError):
    pass


def gpu_snapshot(physical_gpu):
    """Read device load without allocating CUDA memory or changing workloads."""
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={physical_gpu}",
            "--query-gpu=uuid,memory.used,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    uuid, memory, free, utilization = [item.strip() for item in result.stdout.strip().split(",")]
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    # The host keeps a small Triton service on both cards. Its idle reservation
    # is compatible with training; active workloads and other owners still wait.
    busy = any(
        device.strip() == uuid
        and pid.strip() != str(os.getpid())
        and Path(name.strip()).name != "tritonserver"
        for device, pid, name in (row.split(",", 2) for row in processes.stdout.splitlines())
    )
    return {
        "uuid": uuid,
        "used_mib": int(memory),
        "free_mib": int(free),
        "utilization_percent": int(utilization),
        "other_compute_workload": busy,
    }


def available_gpu(physical_gpu=0, *, allow_busy=False):
    return _admit_gpu(physical_gpu, allow_busy=allow_busy)["uuid"]


def _admit_gpu(physical_gpu, *, allow_busy):
    state = gpu_snapshot(physical_gpu)
    if allow_busy:
        if state["free_mib"] < 2048:
            raise GpuBusy(f"Physical GPU {physical_gpu} lacks free memory for a shared check")
        return state
    if (
        state["other_compute_workload"]
        or state["used_mib"] > 2048
        or state["free_mib"] < 32768
        or state["utilization_percent"] > 5
    ):
        raise GpuBusy(f"Physical GPU {physical_gpu} is busy; leave unrelated work running")
    return state


@dataclass(frozen=True)
class TrainingGpu:
    physical_index: int
    shared: bool
    concurrent_runs: int
    before: dict

    @classmethod
    def select(cls, device, *, shared, concurrent_runs):
        """Make the selected physical GPU visible as cuda:0 before importing torch."""
        physical_index = int(device.split(":")[1])
        before = _admit_gpu(physical_index, allow_busy=shared)
        os.environ["CUDA_VISIBLE_DEVICES"] = before["uuid"]
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        return cls(physical_index, shared, concurrent_runs, before)

    def policy(self):
        return {
            "physical_gpu": self.physical_index,
            "shared": self.shared,
            "concurrent_runs": self.concurrent_runs,
        }

    def open_budget(self, root):
        from pretrain.pipeline.budget import Budget

        ledger = Path(root) / "budget.json"
        if not ledger.is_file():
            raise FileNotFoundError(f"Shared budget ledger does not exist: {ledger}")
        budget = Budget.from_ledger(
            root, device=self.before["uuid"], setup_seconds=300, max_concurrent=self.concurrent_runs
        )
        budget.initialize()
        return budget

    @contextmanager
    def monitor(self, output, tracker=None):
        """Measure this process's CUDA allocation separately from shared device use."""
        import torch

        from pretrain.metadata import atomic_json

        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        try:
            yield
        finally:
            values = {
                "runtime/wall_seconds": time.perf_counter() - started,
                "runtime/peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "runtime/peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            atomic_json(
                Path(output) / "gpu.json",
                {
                    "physical_gpu": self.physical_index,
                    "before": self.before,
                    "after": gpu_snapshot(self.physical_index),
                    **values,
                },
            )
            if tracker:
                tracker.summary(values)
