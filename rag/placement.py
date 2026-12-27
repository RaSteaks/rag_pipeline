"""Estimate local GGUF weight placement without reading or allocating tensor data."""

import platform
import re
import sys

import psutil

from .config import Problem

MIB = 1024 * 1024
DEFAULT_RESERVE_MB = 1024
DEVICE_ID = r"[A-Za-z][A-Za-z0-9_.-]{0,63}"
DEVICE_LINE = re.compile(
    rf"^\s*({DEVICE_ID}):\s*(.+?)\s+\((\d+) MiB,\s*(\d+) MiB free\)\s*$", re.MULTILINE
)


def memory_snapshot(output: str, *, installed: bool):
    """Only advertise devices the configured llama-server can actually select."""
    ram = psutil.virtual_memory()
    devices = []
    apple = sys.platform == "darwin" and platform.machine() == "arm64"
    for key, name, total, free in DEVICE_LINE.findall(output):
        if key.upper() in ("CPU", "BLAS", "ACCELERATE") or key.lower() == "none" or not int(total):
            continue
        shared = apple and key.upper().startswith(("MTL", "METAL"))
        available = min(int(total), int(free)) * MIB
        # Metal may report almost the whole physical pool as free, even while
        # other applications are using it. This memory is shared with the CPU.
        devices.append(
            {
                "id": key,
                "name": name,
                "total_bytes": int(total) * MIB,
                "available_bytes": min(available, ram.available) if shared else available,
                "shared": shared,
            }
        )
    status = "ready" if devices else "unknown"
    if not installed:
        status = "missing"
    elif (
        not devices
        and "Available devices:" in output
        and not output.split("Available devices:")[-1].strip()
    ):
        status = "cpu"
    return {
        "ram": {"total_bytes": ram.total, "available_bytes": ram.available},
        "devices": devices,
        "status": status,
    }


def block_sizes(tensors, count, data_bytes):
    """Use GGUF byte offsets, not parameter counts: quantizations vary within one model."""
    sizes = [0] * count
    experts = [0] * count
    output = 0
    end = data_bytes
    for offset, name in sorted(tensors, reverse=True):
        if offset >= end:
            return None
        match = re.match(r"blk\.(\d+)\.", name)
        if match and int(match[1]) < count:
            layer = int(match[1])
            sizes[layer] += end - offset
            if "_exps." in name:
                experts[layer] += end - offset
        elif name.startswith(("output.", "output_norm.", "cls.", "cls_output.")):
            output += end - offset
        end = offset
    if not all(sizes):
        return None
    return sizes, experts, output


def plan(info, memory, *, device=None, reserve_mb=DEFAULT_RESERVE_MB, cpu_moe=0):
    """Build the slider's cumulative estimates and the loader's initial GPU cap."""
    devices = memory["devices"]
    if device:
        gpu = next((d for d in devices if d["id"] == device), None)
        if not gpu:
            raise Problem("所选 GPU 当前不可用，请刷新设备后重新选择。", 409)
    else:
        # A single conservative budget, never the sum of unrelated devices.
        gpu = max(devices, key=lambda d: d["available_bytes"], default=None)

    count = info["n_layer"]
    size = info["size_bytes"]
    layout = info.get("block_sizes")
    curve = []
    suggested = None
    if count and count < 1000 and not info.get("sharded"):
        if layout:
            sizes, experts, output = layout
            # llama.cpp counts the output slot before the last repeating
            # blocks. Input embeddings stay on the host. MoE overrides start
            # at block zero, not at the boundary of the GPU split.
            curve = [0, output]
            for index in reversed(range(count)):
                saved = experts[index] if cpu_moe == -1 or index < cpu_moe else 0
                curve.append(curve[-1] + sizes[index] - saved)
        else:
            curve = [size * i // (count + 1) for i in range(count + 2)]
        if gpu:
            budget = max(0, gpu["available_bytes"] - reserve_mb * MIB)
            suggested = max((i for i, cost in enumerate(curve) if 0 < cost <= budget), default=0)
    if memory["status"] == "cpu":
        suggested = 0
    basis = "tensors" if layout else "file"
    return {
        "model_id": info["model_id"],
        "device": gpu["id"] if gpu else None,
        "reserve_mb": reserve_mb,
        "suggested_gpu_layers": suggested,
        "gpu_weight_bytes": curve,
        "basis": basis if curve else "unknown",
    }
