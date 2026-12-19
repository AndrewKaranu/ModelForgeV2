"""Validate the dense Safetensors subset supported by deployment exports."""

import json
import os
import re
import stat
import struct
from math import prod
from pathlib import Path
from typing import BinaryIO

SAFE_SHARD = re.compile(r"model(?:-[0-9]+-of-[0-9]+)?\.safetensors")
INDEX = "model.safetensors.index.json"
_META_BYTES = 16 * 1024 * 1024
_FP_BYTES = {"F16": 2, "BF16": 2, "F32": 4}
_WRAPPER = re.compile(r"lora_|\.base_layer\.|\.modules_to_save\.|base_model\.model\.|bitsandbytes|quant_state|absmax|quant_map|\.qweight$|\.qzeros$", re.I)


class InvalidWeights(ValueError):
    """This is not a complete standalone dense checkpoint."""


class UnsupportedBase(InvalidWeights):
    """The exact pinned base is not a plain dense checkpoint."""


def open_regular(path: Path, *, follow_symlinks: bool = False, dir_fd: int | None = None) -> BinaryIO:
    nofollow = 0 if follow_symlinks else getattr(os, "O_NOFOLLOW", 0)
    desc = os.open(path, os.O_RDONLY | nofollow | getattr(os, "O_NONBLOCK", 0), dir_fd=dir_fd)
    try:
        if not stat.S_ISREG(os.fstat(desc).st_mode):
            raise InvalidWeights("A model file is not a regular file.")
        return os.fdopen(desc, "rb")
    except BaseException:
        os.close(desc)
        raise


def _unique(pairs: list[tuple[str, object]]) -> dict:
    value = dict(pairs)
    if len(value) != len(pairs):
        raise InvalidWeights("A model metadata object contains duplicate entries.")
    return value


def read_object(handle: BinaryIO, limit: int, *, count: int | None = None) -> dict:
    if count is not None and not 0 < count <= limit:
        raise InvalidWeights("A model metadata header exceeds the supported size.")
    raw = handle.read(limit + 1 if count is None else count)
    if (count is not None and len(raw) != count) or len(raw) > limit:
        raise InvalidWeights("A model metadata object is truncated or exceeds the supported size.")
    try:
        result = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError) as exc:
        raise InvalidWeights("A model metadata object is invalid.") from exc
    if not isinstance(result, dict):
        raise InvalidWeights("A model metadata object is invalid.")
    return result


def _config(folder: Path, *, base: bool) -> dict:
    with open_regular(folder / "config.json", follow_symlinks=base) as handle:
        config = read_object(handle, 1024 * 1024)
    # Reject every mechanism that would ask Transformers to change representation or load model code.
    if any(config.get(field) is not None for field in ("quantization_config", "compression_config", "auto_map")):
        error = UnsupportedBase if base else InvalidWeights
        raise error("This checkpoint needs quantized weights or custom model code.")
    if not isinstance(config.get("model_type"), str) or not config["model_type"]:
        raise InvalidWeights("The checkpoint has no model architecture.")
    return config


def _inspect_shard(handle: BinaryIO, *, base: bool, expected_dtype: str | None) -> tuple[set[str], int]:
    prefix = handle.read(8)
    if len(prefix) != 8:
        raise InvalidWeights("A Safetensors header is truncated.")
    count = struct.unpack("<Q", prefix)[0]
    entries = read_object(handle, _META_BYTES, count=count)
    metadata = entries.pop("__metadata__", {})
    if not isinstance(metadata, dict) or any(not isinstance(v, str) for v in metadata.values()):
        raise InvalidWeights("Safetensors metadata is invalid.")
    if not entries:
        raise InvalidWeights("A Safetensors shard is empty.")
    offsets = []
    dense_bytes = 0
    for name, tensor in entries.items():
        if not isinstance(tensor, dict) or set(tensor) != {"dtype", "shape", "data_offsets"}:
            raise InvalidWeights("A Safetensors tensor description is invalid.")
        dtype, shape, extent = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
        if not name or _WRAPPER.search(name) or not isinstance(dtype, str) or dtype not in _FP_BYTES or (not base and dtype == "F32"):
            error = UnsupportedBase if base else InvalidWeights
            raise error("The checkpoint contains quantized, wrapped, or non-16-bit model tensors.")
        if expected_dtype is not None and dtype != expected_dtype:
            raise InvalidWeights("An exported weight does not use the training run's recorded precision.")
        if (not isinstance(shape, list) or len(shape) > 16
                or any(type(n) is not int or not 0 < n <= 2**40 for n in shape)
                or not isinstance(extent, list) or len(extent) != 2
                or any(type(n) is not int or n < 0 for n in extent)):
            raise InvalidWeights("A Safetensors tensor shape or byte range is invalid.")
        start, end = extent
        elements = prod(shape)
        if end - start != elements * _FP_BYTES[dtype]:
            raise InvalidWeights("A Safetensors byte range does not match a tensor's shape.")
        dense_bytes += elements * 2
        offsets.append((start, end))
    last = 0
    for start, end in sorted(offsets):
        if start != last:
            raise InvalidWeights("Safetensors tensor data overlaps or has gaps.")
        last = end
    if last != os.fstat(handle.fileno()).st_size - 8 - count:
        raise InvalidWeights("Safetensors data has missing or extra bytes.")
    return set(entries), dense_bytes


def inspect_weights(folder: Path, *, base: bool = False, expected_dtype: str | None = None) -> int:
    """Validate a complete dense checkpoint, returning its decoded 16-bit weight size.

    HF cache snapshots store symlinks to local blobs. This is allowed only for the
    independently resolved training base, never for files produced by an export.
    """
    _config(folder, base=base)
    if (folder / "adapter_config.json").exists():
        raise (UnsupportedBase if base else InvalidWeights)("This checkpoint is an adapter, not a standalone model.")
    shards = sorted(path for path in folder.iterdir() if SAFE_SHARD.fullmatch(path.name))
    if not shards or len(shards) > 4096:
        raise InvalidWeights("The standalone model has missing or unsupported weight shards.")
    actual, dense_bytes = {}, 0
    for path in shards:
        with open_regular(path, follow_symlinks=base) as handle:
            keys, size = _inspect_shard(handle, base=base, expected_dtype=expected_dtype)
        if actual.keys() & keys:
            raise InvalidWeights("A model tensor is present in multiple shards.")
        actual.update(dict.fromkeys(keys, path.name))
        dense_bytes += size
    index = folder / INDEX
    if len(shards) == 1 and shards[0].name == "model.safetensors":
        if os.path.lexists(index):
            raise InvalidWeights("One-file and sharded weight layouts cannot be mixed.")
    else:
        if any(path.name == "model.safetensors" for path in shards):
            raise InvalidWeights("One-file and sharded weight layouts cannot be mixed.")
        with open_regular(index, follow_symlinks=base) as handle:
            mapping = read_object(handle, _META_BYTES).get("weight_map")
        if mapping != actual:
            raise InvalidWeights("The weight index does not exactly match all Safetensors shards.")
    return dense_bytes
