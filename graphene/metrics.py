
import time
import torch

class Metrics:
    def __init__(self, device, batch_size=1):
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.start_time = None
        self.token_times = []
        self.token_counts =[]

    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        return time.perf_counter()

    def start(self):
        self.token_times = []
        self.token_counts = []
        self.start_time = self._now()

    def record_token(self, num_tokens=None):
        if self.start_time is None:
            raise RuntimeError("Call start() before generation starts")
        self.token_times.append(self._now())
        self.token_counts.append(self.batch_size if num_tokens else num_tokens)

    def summary(self):
        result = {
            "ttft": None,
            "tpot": None,
            "decode": None,
        }

        if not self.token_times:
            return result

        result["ttft"] = (
            self.token_times[0] - self.start_time
        ) * 1000

        decode_steps = len(self.token_times) - 1

        if decode_steps > 0:
            decode_seconds = (
                self.token_times[-1] - self.token_times[0]
            )

            result["tpot"] = (
                decode_seconds * 1000 / decode_steps
            )

            if decode_seconds > 0:
                result["decode"] = (
                    sum(self.token_counts[1:]) / decode_seconds
                )

        return result

    def report(self):
        result = self.summary()

        print("\n========== Inference Metrics ==========")
        print(f"TTFT:   {result['ttft']:.2f} ms"
              if result["ttft"] is not None else "TTFT: N/A")

        print(f"TPOT:   {result['tpot']:.2f} ms"
              if result["tpot"] is not None else "TPOT: N/A")

        print(f"Decode: {result['decode']:.2f} tok/s"
              if result["decode"] is not None else "Decode: N/A")

        print("=======================================\n")
