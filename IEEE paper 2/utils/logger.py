import csv
import logging
import os
import time
from pathlib import Path
from typing import Dict, Any


class ECOGLogger:
    def __init__(self, log_dir: str, run_name: str = "run", use_tensorboard: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.run_name = run_name
        self.csv_path = self.log_dir / f"{run_name}_metrics.csv"
        self._csv_initialized = False
        self._writer = None
        self._csv_file = None
        self._all_fields: set = set()
        self.start_time = time.time()

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s | %(levelname)s | %(message)s",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(self.log_dir / f"{run_name}.log"),
            ],
        )
        self.log = logging.getLogger(run_name)

        if use_tensorboard:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb = SummaryWriter(log_dir=str(self.log_dir / "tb" / run_name))
            except ImportError:
                self.tb = None
        else:
            self.tb = None

    def log_episode(self, episode: int, metrics: Dict[str, Any]) -> None:
        row = {"episode": episode, "elapsed_s": round(time.time() - self.start_time, 1)}
        row.update(metrics)

        new_keys = [k for k in row if k not in self._all_fields]
        if new_keys or not self._csv_initialized:
            # Rebuild CSV with extended fieldnames (rewrite from scratch if needed)
            self._all_fields.update(row.keys())
            fieldnames = ["episode", "elapsed_s"] + [
                k for k in self._all_fields if k not in ("episode", "elapsed_s")
            ]
            if self._csv_file:
                self._csv_file.close()
            mode = "a" if self._csv_initialized and not new_keys else "w"
            self._csv_file = open(self.csv_path, mode, newline="")
            self._writer = csv.DictWriter(
                self._csv_file, fieldnames=fieldnames, extrasaction="ignore"
            )
            if mode == "w":
                self._writer.writeheader()
            self._csv_initialized = True

        # Fill missing keys with empty string so writerow never raises
        full_row = {k: "" for k in self._all_fields}
        full_row.update(row)
        self._writer.writerow(full_row)
        self._csv_file.flush()

        if self.tb is not None:
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    self.tb.add_scalar(k, v, episode)

        msg = " | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                         for k, v in metrics.items())
        self.log.info(f"Episode {episode:04d} | {msg}")

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.tb is not None:
            self.tb.add_scalar(tag, value, step)

    def info(self, msg: str) -> None:
        self.log.info(msg)

    def close(self) -> None:
        if self._csv_file:
            self._csv_file.close()
        if self.tb:
            self.tb.close()
