"""Build local, self-contained deployment exports from a verified published adapter."""

import http.client
import json
import logging
import os
import re
import stat
import struct
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from shutil import copyfileobj, disk_usage
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic
from typing import BinaryIO, Literal
from zipfile import ZIP_STORED, ZipFile

from .adapter_export import ExportArtifactError, build_export, check_export_readiness, unpack_export
from .artifact_store import ArtifactStore
from .compute_inventory import _kill_group, _wait_exit
from .dataset_contracts import ArtifactRef, _Contract
from .local_attempt_host import worker_environment
from .process_lock import gpu_lock_path, try_lock
from .training_contracts import ModelArtifactManifest

Target = Literal["merged", "gguf", "ollama"]
Phase = Literal["idle", "running", "ready", "failed"]
_SUFFIX = {"merged": "merged-safetensors.zip", "gguf": "q4_k_m.gguf", "ollama": "ollama.json"}
_SAFE_SHARD = re.compile(r"model(?:-[0-9]+-of-[0-9]+)?\.safetensors")
_SAFE_FILES = {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "model.safetensors.index.json", "vocab.json", "merges.txt", "tokenizer.model",
}
_LOGGER = logging.getLogger(__name__)


class ExportBlocked(ValueError):
    pass


class ExportStatus(_Contract):
    state: Phase
    message: str | None = None
    download: bool = False
    ollama_model: str | None = None


class DeploymentStatus(_Contract):
    merged: ExportStatus
    gguf: ExportStatus
    ollama: ExportStatus


class StartExport(_Contract):
    target: Target


class ExportConfig:
    def __init__(self, runtime_python: str | None):
        self.runtime_python = Path(runtime_python).absolute() if runtime_python else None
        self.converter = self._local_tool("MODELFORGE_GGUF_CONVERTER")
        self.converter_python = self._local_tool("MODELFORGE_GGUF_PYTHON") or self.runtime_python
        self.quantizer = self._local_tool("MODELFORGE_GGUF_QUANTIZER")

    @staticmethod
    def _local_tool(variable: str) -> Path | None:
        value = os.environ.get(variable)
        return Path(value) if value and Path(value).is_absolute() else None

    def unavailable(self, target: Target, *, reusable_gguf: bool = False) -> str | None:
        if target == "ollama" and reusable_gguf:
            return None
        if sys.platform != "linux" or not self.runtime_python or not self.runtime_python.is_file():
            return "Configure the local Unsloth training runtime on Linux or WSL2 before building a deployment export."
        if target != "merged":
            if not self.converter or not self.converter.is_file() or self.converter.name != "convert_hf_to_gguf.py":
                return "Set MODELFORGE_GGUF_CONVERTER to the absolute path of llama.cpp’s convert_hf_to_gguf.py."
            if not self.converter_python or not os.access(self.converter_python, os.X_OK):
                return "Configure a local Python with the llama.cpp conversion dependencies."
            if not self.quantizer or not os.access(self.quantizer, os.X_OK) or not self.quantizer.is_file():
                return "Set MODELFORGE_GGUF_QUANTIZER to the absolute path of llama.cpp’s llama-quantize."
        return None


def _gguf_ref(handle: BinaryIO) -> ArtifactRef:
    header = handle.read(24)
    if len(header) != 24 or header[:4] != b"GGUF":
        raise ExportBlocked("The offline converter didn't produce a valid GGUF file.")
    version, tensors, metadata = struct.unpack("<IQQ", header[4:])
    if version not in {2, 3} or not 0 < tensors <= 10_000_000 or not 0 < metadata <= 1_000_000:
        raise ExportBlocked("The offline converter produced an unsupported GGUF header.")
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    if size <= 24:
        raise ExportBlocked("The offline converter produced an incomplete GGUF file.")
    handle.seek(0)
    digest = file_digest(handle, "sha256").hexdigest()
    handle.seek(0)
    return ArtifactRef(sha256=digest, size_bytes=size)


def _ollama_request(method: str, path: str, body=None, *, length: int | None = None) -> tuple[int, dict]:
    """Direct localhost only: no environment proxy, redirects, registry, or user-selected URL."""
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=45)
    headers = {}
    if isinstance(body, dict):
        body = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif length is not None:
        headers = {"Content-Length": str(length), "Content-Type": "application/octet-stream"}
    try:
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        if method == "HEAD":
            return response.status, {}
        raw = response.read(64 * 1024 + 1)
        try:
            data = json.loads(raw) if len(raw) <= 64 * 1024 else {}
        except (ValueError, RecursionError):
            data = {}
        return response.status, data if isinstance(data, dict) else {}
    except (OSError, http.client.HTTPException):
        raise ExportBlocked("Couldn't reach Ollama on this controller’s 127.0.0.1:11434. Start it locally and retry.") from None
    finally:
        connection.close()


def require_ollama() -> None:
    status, info = _ollama_request("GET", "/api/version")
    if status != 200 or not isinstance(info.get("version"), str):
        raise ExportBlocked("A local Ollama server wasn't detected on port 11434.")


def register_ollama(gguf: BinaryIO, name: str, verified: ArtifactRef | None = None) -> None:
    require_ollama()
    # Refuse a tag that is already present. Ollama does not provide an atomic create-if-absent API.
    status, _ = _ollama_request("POST", "/api/show", {"model": name})
    if status == 200:
        raise ExportBlocked(f"Ollama already has {name}. ModelForge left it unchanged; inspect it in Ollama.")
    if status != 404:
        raise ExportBlocked("Couldn't check for an existing model in Ollama. Update it and retry.")
    ref = verified or _gguf_ref(gguf)
    digest = f"sha256:{ref.sha256}"
    route = f"/api/blobs/{digest}"
    status, _ = _ollama_request("HEAD", route)
    if status == 404:
        status, _ = _ollama_request("POST", route, gguf, length=ref.size_bytes)
        if status not in {200, 201}:
            raise ExportBlocked("Ollama couldn't store the GGUF. Check its disk space and try again.")
    elif status != 200:
        raise ExportBlocked("Ollama couldn't check its local model storage.")
    status, data = _ollama_request("POST", "/api/create", {
        "model": name, "files": {"model.gguf": digest}, "stream": False,
    })
    if status != 200 or data.get("status") != "success":
        raise ExportBlocked("Ollama couldn't create the model from this GGUF. Try downloading the GGUF instead.")
    status, _ = _ollama_request("POST", "/api/show", {"model": name})
    if status != 200:
        raise ExportBlocked(f"Ollama reported success but ModelForge couldn't verify {name}. Check it in Ollama.")


def _open_regular(path: Path) -> BinaryIO:
    desc = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    try:
        if not stat.S_ISREG(os.fstat(desc).st_mode):
            raise ExportBlocked("An export file is not a regular file.")
        return os.fdopen(desc, "rb")
    except BaseException:
        os.close(desc)
        raise


def _merged_files(folder: Path) -> list[Path]:
    files = sorted(path for path in folder.iterdir() if path.name in _SAFE_FILES or _SAFE_SHARD.fullmatch(path.name))
    names = {path.name for path in files}
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= names or not any(_SAFE_SHARD.fullmatch(n) for n in names):
        raise ExportBlocked("The runtime did not produce standalone model and tokenizer files.")
    with _open_regular(folder / "config.json") as config_file:
        config = json.loads(config_file.read(1024 * 1024 + 1))
    if not isinstance(config, dict) or config.get("quantization_config") or config.get("auto_map"):
        raise ExportBlocked("The merged model would still require quantized base weights or custom model code.")
    if "model.safetensors" not in names:
        index = folder / "model.safetensors.index.json"
        if not index.is_file():
            raise ExportBlocked("The merged model is missing its weight shard index.")
        with _open_regular(index) as handle:
            shards = set(json.loads(handle.read(32 * 1024 * 1024 + 1))["weight_map"].values())
        if not shards or any(not _SAFE_SHARD.fullmatch(name) or name not in names for name in shards):
            raise ExportBlocked("The merged model is missing a weight shard.")
    for path in files:
        with _open_regular(path) as handle:
            if not handle.read(1):
                raise ExportBlocked("The merge produced an empty model file.")
    return files


class DeploymentExports:
    """One worker per controller, independent of browser requests. Only finished files become visible."""

    def __init__(self, root: Path, config: ExportConfig):
        self.root, self.config = root / "deployment-exports", config
        self.lock = Lock()
        self.stop = Event()
        self.worker: Thread | None = None
        self.active: tuple[str, Target] | None = None
        self.errors: dict[tuple[str, Target], str] = {}
        self.invalid: set[tuple[str, Target]] = set()

    def path(self, reference: ArtifactRef, target: Target) -> Path:
        return self.root / reference.sha256 / _SUFFIX[target]

    @staticmethod
    def model_name(reference: ArtifactRef) -> str:
        return f"modelforge-{reference.sha256[:24]}"

    def _checked_path(self, reference: ArtifactRef, target: Target) -> Path:
        path = self.path(reference, target)
        if self.root.is_symlink() or path.parent.is_symlink():
            raise ExportBlocked("The local deployment export folder is not a private ModelForge directory.")
        return path

    def _available(self, reference: ArtifactRef, target: Target) -> bool:
        try:
            path = self._checked_path(reference, target)
        except ExportBlocked:
            return False
        return ((reference.sha256, target) not in self.invalid and path.is_file() and not path.is_symlink()
                and (target == "ollama" or (self._checksum(path).is_file() and not self._checksum(path).is_symlink())))

    @staticmethod
    def _checksum(path: Path) -> Path:
        return path.with_name(path.name + ".checksum.json")

    def _publish(self, staged: Path, target: Path) -> None:
        with _open_regular(staged) as stream:
            ref = ArtifactRef(sha256=file_digest(stream, "sha256").hexdigest(), size_bytes=os.fstat(stream.fileno()).st_size)
            os.fsync(stream.fileno())
        checksum = self._checksum(staged)
        with checksum.open("x", encoding="utf-8") as receipt:
            receipt.write(ref.model_dump_json())
            receipt.flush()
            os.fsync(receipt.fileno())
        staged.replace(target)
        checksum.replace(self._checksum(target))

    def status(self, reference: ArtifactRef, target: Target) -> ExportStatus:
        with self.lock:
            if self.active == (reference.sha256, target):
                return ExportStatus(state="running")
            if self._available(reference, target):
                return ExportStatus(state="ready", download=target != "ollama",
                                    ollama_model=self.model_name(reference) if target == "ollama" else None)
            if message := self.errors.get((reference.sha256, target)):
                return ExportStatus(state="failed", message=message)
            message = self.config.unavailable(target, reusable_gguf=self._available(reference, "gguf"))
            return ExportStatus(state="idle", message=message)

    def start(self, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest,
              store: ArtifactStore, target: Target) -> None:
        with self.lock:
            if self._available(reference, target) or self.active == (reference.sha256, target):
                return
            if self.stop.is_set():
                raise ExportBlocked("The controller is shutting down. Start it again, then retry.")
            if self.active is not None:
                raise ExportBlocked("Another export is running. Wait for it to finish and try again.")
            if message := self.config.unavailable(target, reusable_gguf=self._available(reference, "gguf")):
                raise ExportBlocked(message)
            check_export_readiness(store, manifest)
            self._checked_path(reference, target)
            self.active = (reference.sha256, target)
            self.errors.pop(self.active, None)
            self.worker = Thread(target=self._run, args=(reference, raw, manifest, store, target), daemon=True)
            try:
                self.worker.start()
            except BaseException:
                self.active = None
                raise

    def close(self) -> None:
        self.stop.set()
        if self.worker is not None:
            self.worker.join(timeout=50)

    def _run(self, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest, store: ArtifactStore, target: Target) -> None:
        error = None
        final = self.path(reference, target)
        try:
            self._checked_path(reference, target)
            final.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".building-", dir=final.parent) as scratch:
                work = Path(scratch)
                if target == "merged":
                    folder = self._merge(reference, raw, manifest, store, work)
                    self._archive(folder, work / final.name, raw)
                    self._publish(work / final.name, final)
                    with self.lock:
                        self.invalid.discard((reference.sha256, target))
                else:
                    if target == "ollama":
                        require_ollama()  # Fail before an expensive conversion if Ollama isn't running.
                    gguf = self.path(reference, "gguf")
                    if not self._available(reference, "gguf"):
                        folder = self._merge(reference, raw, manifest, store, work)
                        self._convert(folder, work)
                        self._publish(work / "model.gguf", gguf)
                        with self.lock:
                            self.invalid.discard((reference.sha256, "gguf"))
                            self.errors.pop((reference.sha256, "gguf"), None)
                    if target == "ollama":
                        if self.stop.is_set():
                            raise ExportBlocked("Export stopped as the controller shut down. Start it again, then retry.")
                        name = self.model_name(reference)
                        stream, size, digest = self.download(reference, "gguf")
                        with stream:
                            register_ollama(stream, name, ArtifactRef(sha256=digest, size_bytes=size))
                        receipt = work / final.name
                        receipt.write_text(json.dumps({"model": name}), encoding="utf-8")
                        receipt.replace(final)
        except (ExportBlocked, ExportArtifactError) as exc:
            error = str(exc)
        except Exception as exc:
            _LOGGER.warning("Deployment export failed (%s)", type(exc).__name__)
            error = "Couldn't finish the export. Check the local runtime, conversion tools and free disk space, then retry."
        finally:
            with self.lock:
                if error:
                    self.errors[(reference.sha256, target)] = error
                self.active = None

    def _command(self, arguments: list[str], work: Path, *, inherited: tuple[int, ...] = ()) -> int:
        env = {**worker_environment(), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "UNSLOTH_DISABLE_STATISTICS": "1", "DO_NOT_TRACK": "1"}
        # Keep normal interpreter and GPU libraries, but not package-install settings, tokens or proxies.
        if self.stop.is_set():
            raise ExportBlocked("Export stopped as the controller shut down. Start it again, then retry.")
        child = subprocess.Popen(arguments, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 start_new_session=True, pass_fds=inherited)
        deadline = monotonic() + 45 * 60
        try:
            while not self.stop.is_set() and monotonic() < deadline:
                if _wait_exit(child, 0.2):
                    _kill_group(child)  # Kill remaining helpers while the process group ID is still reserved.
                    return child.wait(timeout=3)
            raise ExportBlocked("The export was stopped before it finished. Reopen ModelForge and retry.")
        finally:
            if child.returncode is None:
                _kill_group(child)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    # A driver can keep a killed process blocked. Its inherited GPU lock remains held until it exits.
                    _LOGGER.warning("A killed export worker is still blocked in the operating system.")

    def _merge(self, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest, store: ArtifactStore, work: Path) -> Path:
        minimum = 2 * (1024 ** 3)
        if disk_usage(work).free < minimum:
            raise ExportBlocked("The export needs more free disk space. Free at least 2 GiB before retrying; larger models need more.")
        fd = try_lock(gpu_lock_path())
        if fd is None:
            raise ExportBlocked("The local GPU is in use. Wait for training or evaluation to finish and retry.")
        try:
            archive, _, _ = build_export(store, reference, raw, manifest)
            adapter, raw_file, merged = work / "adapter", work / "source.json", work / "merged"
            with archive:
                unpack_export(archive, adapter)
            raw_file.write_bytes(raw)
            code = self._command([str(self.config.runtime_python), "-I", "-m", "modelforge.export_runtime",
                                  str(adapter), str(raw_file), str(merged)], work, inherited=(fd,))
            if code != 0:
                raise ExportBlocked({
                    20: "The exact training base isn't in this runtime’s local cache. Restore it and retry.",
                    21: "The saved adapter or tokenizer doesn't match its training recipe.",
                    22: "The GPU ran out of memory during the merge. Free GPU memory or use the adapter ZIP.",
                }.get(code, "The locked Unsloth runtime couldn't merge this model. Use the adapter ZIP or check the runtime."))
        finally:
            os.close(fd)
        _merged_files(merged)
        return merged

    def _archive(self, folder: Path, destination: Path, raw: bytes) -> None:
        with ZipFile(destination, "x", compression=ZIP_STORED) as archive:
            archive.writestr("modelforge-source.json", raw)
            for path in _merged_files(folder):
                with _open_regular(path) as source, archive.open(f"model/{path.name}", "w", force_zip64=True) as dest:
                    copyfileobj(source, dest, length=1024 * 1024)

    def _convert(self, folder: Path, work: Path) -> None:
        f16, quantized = work / "f16.gguf", work / "model.gguf"
        if self._command([str(self.config.converter_python), str(self.config.converter), str(folder),
                          "--outfile", str(f16), "--outtype", "f16"], work) != 0:
            raise ExportBlocked("llama.cpp couldn't convert this model. Check its dependencies and architecture support.")
        with _open_regular(f16) as handle:
            if handle.read(4) != b"GGUF":
                raise ExportBlocked("llama.cpp did not produce a GGUF file.")
        if self._command([str(self.config.quantizer), str(f16), str(quantized), "Q4_K_M"], work) != 0:
            raise ExportBlocked("llama.cpp couldn't quantize this model to GGUF Q4_K_M.")
        with _open_regular(quantized) as handle:
            _gguf_ref(handle)

    def download(self, reference: ArtifactRef, target: Literal["merged", "gguf"]) -> tuple[BinaryIO, int, str]:
        try:
            path = self._checked_path(reference, target)
            with _open_regular(self._checksum(path)) as record:
                try:
                    expected = ArtifactRef.model_validate_json(record.read(4096))
                except ValueError:
                    raise self._damaged(reference, target) from None
            handle = _open_regular(path)
        except FileNotFoundError:
            raise ExportBlocked("This export is not ready. Build it first, then download it.") from None
        try:
            size = os.fstat(handle.fileno()).st_size
            digest = file_digest(handle, "sha256").hexdigest()
            handle.seek(0)
            if expected.sha256 != digest or expected.size_bytes != size:
                raise self._damaged(reference, target)
            return handle, size, digest
        except BaseException:
            handle.close()
            raise

    def _damaged(self, reference: ArtifactRef, target: Target) -> ExportBlocked:
        message = "The saved deployment export did not verify. Reopen the Model tab and build it again."
        with self.lock:
            key = (reference.sha256, target)
            self.invalid.add(key)
            self.errors[key] = message
        return ExportBlocked(message)
