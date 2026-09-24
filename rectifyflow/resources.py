from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ResourceSample:
    cpu_percent: float
    rss_mib: float
    gpu_memory_mib: float | None = None
    gpu_power_w: float | None = None
    gpu_temperature_c: float | None = None


@dataclass
class ResourceSampler:
    config: dict[str, Any]
    samples: list[ResourceSample] = field(default_factory=list)
    _stop: threading.Event = field(default_factory=threading.Event, init=False)
    _thread: threading.Thread | None = field(default=None, init=False)
    _nvml: Any = field(default=None, init=False)
    _handle: Any = field(default=None, init=False)

    def __enter__(self) -> "ResourceSampler":
        if not bool(self.config.get("enabled", True)):
            return self
        self._init_nvml()
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._nvml is not None:
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def _init_nvml(self) -> None:
        if not bool(self.config.get("gpu_sampling", True)):
            return
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(int(self.config.get("gpu_index", 0)))
        except Exception:
            self._nvml = None
            self._handle = None

    def _sample_loop(self) -> None:
        import psutil

        process = psutil.Process(os.getpid())
        cpu_count = max(1, int(psutil.cpu_count(logical=True) or 1))
        process.cpu_percent(None)
        interval = max(0.05, float(self.config.get("sample_interval_seconds", 0.2)))
        while not self._stop.wait(interval):
            rss = process.memory_info().rss / (1024 * 1024)
            cpu = process.cpu_percent(None) / cpu_count
            gpu_memory = power = temperature = None
            if self._nvml is not None and self._handle is not None:
                try:
                    gpu_memory = self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / (1024 * 1024)
                    power = self._nvml.nvmlDeviceGetPowerUsage(self._handle) / 1000.0
                    temperature = float(
                        self._nvml.nvmlDeviceGetTemperature(
                            self._handle, self._nvml.NVML_TEMPERATURE_GPU
                        )
                    )
                except Exception:
                    pass
            self.samples.append(ResourceSample(cpu, rss, gpu_memory, power, temperature))

    def metrics(self) -> dict[str, Any]:
        interval = max(0.05, float(self.config.get("sample_interval_seconds", 0.2)))

        def values(name: str) -> list[float]:
            return [float(value) for sample in self.samples if (value := getattr(sample, name)) is not None]

        cpu = values("cpu_percent")
        ram = values("rss_mib")
        gpu = values("gpu_memory_mib")
        power = values("gpu_power_w")
        temperature = values("gpu_temperature_c")
        return {
            "resource_samples": len(self.samples),
            "peak_cpu_percent": max(cpu) if cpu else None,
            "mean_cpu_percent": sum(cpu) / len(cpu) if cpu else None,
            "peak_ram_mib": max(ram) if ram else None,
            "mean_ram_mib": sum(ram) / len(ram) if ram else None,
            "peak_gpu_memory_mib": max(gpu) if gpu else None,
            "mean_gpu_memory_mib": sum(gpu) / len(gpu) if gpu else None,
            "peak_gpu_power_w": max(power) if power else None,
            "mean_gpu_power_w": sum(power) / len(power) if power else None,
            "peak_gpu_temperature_c": max(temperature) if temperature else None,
            "estimated_gpu_energy_j": sum(power) * interval if power else None,
        }
