import os
from multiprocessing import current_process

import numpy as np


def prepare(x, stop=False):
    if stop and current_process().name.startswith("LokyProcess"):
        os._exit(23)
    return np.ascontiguousarray(x, dtype=float)
