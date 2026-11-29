from contextlib import nullcontext
from math import isfinite as _isfinite
from types import SimpleNamespace

from _fake import imported, plan

imported("torch")
bfloat16, float16 = "bfloat16", "float16"
no_grad = nullcontext


class OutOfMemoryError(RuntimeError):
    pass


class Tensor:
    def __init__(self, values):
        self.values = values

    @property
    def shape(self):
        return (len(self.values), len(self.values[0])) if isinstance(self.values[0], list) else (len(self.values),)

    def __getitem__(self, key):
        row, columns = key
        return self.values[row][columns]

    def all(self):
        return all(self.values)


def isfinite(tensor):
    return Tensor([_isfinite(value) for value in tensor.values])


cuda = SimpleNamespace(
    reset_peak_memory_stats=lambda: None, max_memory_reserved=lambda: plan("reserved_mib", 100) * 2**20)
