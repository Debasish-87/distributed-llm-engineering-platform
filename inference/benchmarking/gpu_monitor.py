import threading
import time


class GPUMonitor:
    def __init__(self, interval=0.1):
        self.interval = interval
        self.running = threading.Event()
        self.thread = None
        self.samples = []
        self.handles = []
        self.initialized = False
        self.pynvml = None

    def start(self):
        import pynvml

        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.initialized = True

        self.handles = [
            pynvml.nvmlDeviceGetHandleByIndex(index)
            for index in range(pynvml.nvmlDeviceGetCount())
        ]

        self.samples = []
        self.running.set()

        self.thread = threading.Thread(
            target=self._collect,
            daemon=True,
        )
        self.thread.start()

    def _collect(self):
        while self.running.is_set():
            for index, handle in enumerate(self.handles):
                try:
                    memory = self.pynvml.nvmlDeviceGetMemoryInfo(handle)
                    utilization = self.pynvml.nvmlDeviceGetUtilizationRates(handle)

                    self.samples.append({
                        "gpu_index": index,
                        "gpu_utilization_percent": utilization.gpu,
                        "memory_utilization_percent": utilization.memory,
                        "memory_used_mb": memory.used / (1024 ** 2),
                    })
                except self.pynvml.NVMLError:
                    continue

            time.sleep(self.interval)

    def stop(self):
        self.running.clear()

        if self.thread is not None:
            self.thread.join()
            self.thread = None

        if self.initialized:
            self.pynvml.nvmlShutdown()
            self.initialized = False

        return self.get_summary()

    def get_summary(self):
        if not self.samples:
            return {
                "gpu_count": len(self.handles),
                "average_gpu_utilization_percent": 0.0,
                "peak_gpu_utilization_percent": 0.0,
                "peak_gpu_memory_mb": 0.0,
                "per_gpu": [],
            }

        per_gpu = []

        for index in range(len(self.handles)):
            gpu_samples = [
                sample for sample in self.samples
                if sample["gpu_index"] == index
            ]

            if not gpu_samples:
                continue

            utilizations = [
                sample["gpu_utilization_percent"]
                for sample in gpu_samples
            ]

            memory_values = [
                sample["memory_used_mb"]
                for sample in gpu_samples
            ]

            per_gpu.append({
                "gpu_index": index,
                "average_utilization_percent": (
                    sum(utilizations) / len(utilizations)
                ),
                "peak_utilization_percent": max(utilizations),
                "peak_memory_mb": max(memory_values),
            })

        all_utilizations = [
            sample["gpu_utilization_percent"]
            for sample in self.samples
        ]

        all_memory = [
            sample["memory_used_mb"]
            for sample in self.samples
        ]

        return {
            "gpu_count": len(self.handles),
            "average_gpu_utilization_percent": (
                sum(all_utilizations) / len(all_utilizations)
            ),
            "peak_gpu_utilization_percent": max(all_utilizations),
            "peak_gpu_memory_mb": max(all_memory),
            "per_gpu": per_gpu,
        }
