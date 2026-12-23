"""Measure actual batches consumed by training, at increasing stream length."""

import gc
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd

from .base import chunks, config, folder, mlflow, run
from .models import scaler


def main():
    import torch
    from torch.utils.data import DataLoader, IterableDataset

    torch.set_num_threads(1)
    c = config()
    path = Path("runtime/size")
    path.mkdir(exist_ok=True, parents=True)
    lines = (c.path / "train.csv").read_bytes().splitlines(keepends=True)
    test = c.model_copy(update={"path": path})
    stats = []

    class Stream(IterableDataset):
        def __iter__(self):
            for z in chunks(test, "train", "chunk"):
                yield from torch.Tensor(z)

    for n in [2, 3, 4]:
        with run(n, "stream-growth", c) as r:
            for size in [1, 1, 10, 50]:
                with (path / "train.csv").open("wb") as f:
                    f.write(lines[0])
                    for _ in range(size):
                        f.writelines(lines[1:])
                gc.collect()
                tracemalloc.start()
                start = time.perf_counter()
                if n == 3:
                    count = sum(
                        len(b) for b in DataLoader(Stream(), batch_size=c.batch)
                    )
                else:
                    count = int(scaler(test, "chunk")[0].n_samples_seen_)
                peak = tracemalloc.get_traced_memory()[1] / 2**20
                tracemalloc.stop()
                assert count == size * (len(lines) - 1)
                if not stats or stats[-1]["lab"] != n or stats[-1]["factor"] != size:
                    stats.append(
                        {
                            "lab": n,
                            "factor": size,
                            "count": count,
                            "peak_MiB": peak,
                            "seconds": time.perf_counter() - start,
                            "run": r.info.run_id,
                        }
                    )
                else:
                    stats[-1].update(peak_MiB=peak, seconds=time.perf_counter() - start)
                mlflow.log_metric("peak_MiB", peak, step=size)
            part = pd.DataFrame(stats).query("lab==@n")
            part.to_csv(folder(n) / "stream_growth.csv", index=False)
            mlflow.log_artifact(str(folder(n) / "stream_growth.csv"))
            print(part.to_string(index=False), flush=True)
            assert np.ptp(part.peak_MiB) < 2


if __name__ == "__main__":
    main()
