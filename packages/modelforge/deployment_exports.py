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
from shutil import copyfileobj, rmtree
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
from .export_weights import SAFE_SHARD, InvalidWeights, inspect_weights, open_regular as _open_regular
from .process_lock import try_lock
from .training_contracts import ModelArtifactManifest
from .worker_protocol import sync_directory

Target = Literal["merged", "gguf", "ollama"]
Phase = Literal["idle", "running", "ready", "failed"]
_SUFFIX = {"merged": "merged-safetensors.zip", "gguf": "q4_k_m.gguf", "ollama": "ollama.json"}
_SAFE_FILES = {
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "model.safetensors.index.json", "vocab.json", "merges.txt", "tokenizer.model",
    "modelforge-merge-provenance.json",
}
_LOGGER = logging.getLogger(__name__)
# Prior exports could contain quantized/wrapped weights. Never consume them as validated output.
_CACHE_VERSION = "validated-v3"
_UNSUPPORTED_BASE = "This adapter’s exact pinned base is not a supported dense checkpoint. Use the adapter ZIP; ModelForge won’t substitute a different base."
_PREQUANTIZED_BASES = {
    "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
    "unsloth/gemma-3-1b-it-unsloth-bnb-4bit",
    "unsloth/Qwen3-1.7B-unsloth-bnb-4bit",
}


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


class OllamaReceipt(_Contract):
    model: str
    gguf: ArtifactRef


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

    def unavailable(self, target: Target, *, reusable_gguf: bool = False,
                    manifest: ModelArtifactManifest | None = None) -> str | None:
        if (
            manifest is not None
            and manifest.base_model.repo_id in _PREQUANTIZED_BASES
            and manifest.resolved_config.recipe.dense_merge_base is None
        ):
            return _UNSUPPORTED_BASE
        if target == "ollama" and reusable_gguf:
            return None
        if sys.platform != "linux" or not self.runtime_python or not self.runtime_python.is_file():
            return "Configure a local Linux/WSL2 training runtime (Unsloth or HF TRL) before building a deployment export."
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


def _ollama_request(method: str, path: str, body=None, *, length: int | None = None, timeout: float = 45) -> tuple[int, dict]:
    """Direct localhost only: no environment proxy, redirects, registry, or user-selected URL."""
    connection = http.client.HTTPConnection("127.0.0.1", 11434, timeout=timeout)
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


def _ollama_has_blob(name: str, expected: ArtifactRef, *, timeout: float = 2) -> bool:
    status, data = _ollama_request("POST", "/api/show", {"model": name}, timeout=timeout)
    if status == 404:
        return False
    if status != 200:
        raise ExportBlocked("Couldn't check the model in local Ollama. Check the server and retry.")
    # Ollama's generated Modelfile names the locally resolved model layer first (not a
    # user alias). A matching standalone layer isn't implied by a tag or by blob HEAD.
    modelfile = data.get("modelfile")
    lines = modelfile.splitlines() if isinstance(modelfile, str) else []
    directives = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    layer = re.fullmatch(r"FROM .*[\\/]blobs[\\/]sha256[-:]([0-9a-f]{64})", directives[0]) if directives else None
    if (not layer or layer[1] != expected.sha256
            or any(line.upper().startswith("ADAPTER ") for line in directives[1:])):
        raise ExportBlocked(f"Ollama already has {name}, but its exact standalone GGUF could not be verified. ModelForge left it unchanged.")
    return True


def register_ollama(gguf: BinaryIO, name: str, verified: ArtifactRef | None = None) -> None:
    ref = verified or _gguf_ref(gguf)
    require_ollama()
    # Lost create responses and failed receipt writes are repairable, but not by
    # adopting a different model with the same name. Ollama has no atomic create-if-absent.
    if _ollama_has_blob(name, ref):
        return
    digest = f"sha256:{ref.sha256}"
    route = f"/api/blobs/{digest}"
    status, _ = _ollama_request("HEAD", route)
    if status == 404:
        status, _ = _ollama_request("POST", route, gguf, length=ref.size_bytes)
        if status not in {200, 201}:
            raise ExportBlocked("Ollama couldn't store the GGUF. Check its disk space and try again.")
    elif status != 200:
        raise ExportBlocked("Ollama couldn't check its local model storage.")
    if _ollama_has_blob(name, ref):
        return
    try:
        status, data = _ollama_request("POST", "/api/create", {
            "model": name, "files": {"model.gguf": digest}, "stream": False,
        })
    except ExportBlocked as original:
        try:
            if _ollama_has_blob(name, ref):
                return
        except ExportBlocked:
            pass  # Preserve the interrupted operation; a later request can reconcile again.
        raise original
    if _ollama_has_blob(name, ref):
        return
    if status != 200 or data.get("status") != "success":
        raise ExportBlocked("Ollama couldn't create the model from this GGUF. Try downloading the GGUF instead.")
    raise ExportBlocked(f"Ollama reported success but ModelForge couldn't verify {name}. Check it in Ollama.")


def _merged_files(folder: Path) -> list[Path]:
    files = sorted(path for path in folder.iterdir() if path.name in _SAFE_FILES or SAFE_SHARD.fullmatch(path.name))
    if not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= {path.name for path in files}:
        raise ExportBlocked("The runtime did not produce standalone model and tokenizer files.")
    try:
        inspect_weights(folder)
        for path in files:
            with _open_regular(path) as handle:
                if not handle.read(1):
                    raise InvalidWeights("An exported model file is empty.")
    except (InvalidWeights, OSError) as exc:
        raise ExportBlocked("The standalone model did not pass dense weight validation. The export was not published.") from exc
    return files


class DeploymentExports:
    """One worker per controller, independent of browser requests. Only finished files become visible."""

    def __init__(self, root: Path, config: ExportConfig):
        self.root, self.config = root / "deployment-exports" / _CACHE_VERSION, config
        self.lock = Lock()
        self.stop = Event()
        self.worker: Thread | None = None
        self.active: tuple[str, Target] | None = None
        self.errors: dict[tuple[str, Target], str] = {}
        self.invalid: set[tuple[str, Target]] = set()

    def path(self, reference: ArtifactRef, target: Target) -> Path:
        folder = self.root / reference.sha256
        if target == "ollama":
            return folder / _SUFFIX[target]
        return folder / target / _SUFFIX[target]

    @staticmethod
    def model_name(reference: ArtifactRef) -> str:
        return f"modelforge-v2-{reference.sha256[:24]}"

    def _checked_path(self, reference: ArtifactRef, target: Target) -> Path:
        path = self.path(reference, target)
        if any(folder.is_symlink() for folder in (
            self.root.parent, self.root, self.root / reference.sha256, path.parent,
        )):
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
        sealed = staged.parent / f".sealed-{target.parent.name}"
        sealed.mkdir(mode=0o700)
        with _open_regular(staged) as stream:
            ref = ArtifactRef(sha256=file_digest(stream, "sha256").hexdigest(), size_bytes=os.fstat(stream.fileno()).st_size)
            os.fsync(stream.fileno())
        payload = sealed / target.name
        staged.replace(payload)
        with self._checksum(payload).open("x", encoding="utf-8") as receipt:
            receipt.write(ref.model_dump_json())
            receipt.flush()
            os.fsync(receipt.fileno())
        sync_directory(sealed)
        if target.parent.exists():
            # A damaged entry can be replaced; a reader can never see a new artifact
            # paired with an old checksum. During repair the directory may briefly be absent.
            target.parent.replace(staged.parent / f".previous-{target.parent.name}")
        sealed.replace(target.parent)
        sync_directory(target.parent.parent)

    def _read_checksum(self, path: Path, *, dir_fd: int | None = None) -> ArtifactRef:
        with _open_regular(self._checksum(path), dir_fd=dir_fd) as record:
            return ArtifactRef.model_validate_json(record.read(4096))

    def _ollama_status(self, reference: ArtifactRef) -> ExportStatus:
        name = self.model_name(reference)
        def stale(message: str) -> ExportStatus:
            return ExportStatus(state="failed", message=message)
        try:
            with _open_regular(self._checked_path(reference, "ollama")) as handle:
                receipt = OllamaReceipt.model_validate_json(handle.read(4096))
            path = self._checked_path(reference, "gguf")
            if not self._available(reference, "gguf") or self._read_checksum(path) != receipt.gguf or receipt.model != name:
                return stale("The saved Ollama receipt no longer matches this export. Build the GGUF and import it again.")
            with _open_regular(path) as handle:
                if os.fstat(handle.fileno()).st_size != receipt.gguf.size_bytes:
                    return stale("The saved GGUF changed. Verify or rebuild it, then import it again.")
            if not _ollama_has_blob(name, receipt.gguf):
                return stale("This model is no longer registered in local Ollama. Import it again.")
            return ExportStatus(state="ready", ollama_model=name)
        except ExportBlocked as exc:
            return stale(str(exc))
        except (ValueError, OSError):
            return stale("Couldn't verify the saved Ollama import. Import again to recheck.")

    def status(self, reference: ArtifactRef, target: Target, manifest: ModelArtifactManifest | None = None) -> ExportStatus:
        with self.lock:
            if self.active == (reference.sha256, target):
                return ExportStatus(state="running")
            available = self._available(reference, target)
            if available and target != "ollama":
                return ExportStatus(state="ready", download=True)
            if message := self.errors.get((reference.sha256, target)):
                return ExportStatus(state="failed", message=message)
            message = self.config.unavailable(target, reusable_gguf=self._available(reference, "gguf"), manifest=manifest)
        # A slow/unavailable daemon must not hold the export thread or other requests behind our state lock.
        if available and target == "ollama":
            return self._ollama_status(reference)
        return ExportStatus(state="idle", message=message)

    def start(self, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest,
              store: ArtifactStore, target: Target) -> None:
        with self.lock:
            if (target != "ollama" and self._available(reference, target)) or self.active == (reference.sha256, target):
                return
            if self.stop.is_set():
                raise ExportBlocked("The controller is shutting down. Start it again, then retry.")
            if self.active is not None:
                raise ExportBlocked("Another export is running. Wait for it to finish and try again.")
            if message := self.config.unavailable(target, reusable_gguf=self._available(reference, "gguf"), manifest=manifest):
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
        fd = None
        try:
            final = self._checked_path(reference, target)
            folder = self.root / reference.sha256
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Inherited by subprocesses, so an orphaned merge/converter protects its
            # scratch after an abrupt controller exit. Other runs have separate folders.
            fd = try_lock(folder / ".build.lock")
            if fd is None:
                raise ExportBlocked("This artifact is being exported by another controller. Wait for it to finish and recheck.")
            for old in folder.glob(".building-*"):
                if old.is_dir() and not old.is_symlink():
                    rmtree(old)
            with TemporaryDirectory(prefix=".building-", dir=folder) as scratch:
                work = Path(scratch)
                if target == "merged":
                    model = self._merge(reference, raw, manifest, store, work, inherited=(fd,))
                    self._archive(model, work / final.name, raw)
                    self._publish(work / final.name, final)
                    with self.lock:
                        self.invalid.discard((reference.sha256, target))
                else:
                    if target == "ollama":
                        require_ollama()  # Fail before an expensive conversion if Ollama isn't running.
                    gguf = self._checked_path(reference, "gguf")
                    if not self._available(reference, "gguf"):
                        model = self._merge(reference, raw, manifest, store, work, inherited=(fd,))
                        self._convert(model, work, inherited=(fd,))
                        self._publish(work / "model.gguf", gguf)
                        with self.lock:
                            self.invalid.discard((reference.sha256, "gguf"))
                            self.errors.pop((reference.sha256, "gguf"), None)
                    if target == "ollama":
                        if self.stop.is_set():
                            raise ExportBlocked("Export stopped as the controller shut down. Start it again, then retry.")
                        name = self.model_name(reference)
                        stream, size, digest = self.download(reference, "gguf")
                        ref = ArtifactRef(sha256=digest, size_bytes=size)
                        with stream:
                            register_ollama(stream, name, ref)
                        receipt = work / final.name
                        with receipt.open("x", encoding="utf-8") as handle:
                            handle.write(OllamaReceipt(model=name, gguf=ref).model_dump_json())
                            handle.flush()
                            os.fsync(handle.fileno())
                        receipt.replace(final)
                        sync_directory(folder)
        except (ExportBlocked, ExportArtifactError) as exc:
            error = str(exc)
        except Exception as exc:
            _LOGGER.warning("Deployment export failed (%s)", type(exc).__name__)
            error = "Couldn't finish the export. Check the local runtime, conversion tools and free disk space, then retry."
        finally:
            if fd is not None:
                os.close(fd)
            with self.lock:
                if error:
                    self.errors[(reference.sha256, target)] = error
                self.active = None

    def _command(self, arguments: list[str], work: Path, *, inherited: tuple[int, ...] = ()) -> int:
        env = {**worker_environment(), "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "UNSLOTH_DISABLE_STATISTICS": "1", "DO_NOT_TRACK": "1", "CUDA_VISIBLE_DEVICES": "",
               "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        # Export is explicitly CPU-only; any trainer/evaluator already using the GPU can continue.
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
            if self.stop.is_set():
                raise ExportBlocked("Export stopped as the controller shut down. Start it again, then retry.")
            raise ExportBlocked("An export stage exceeded its 45-minute limit. Try a smaller model or use the adapter ZIP.")
        finally:
            if child.returncode is None:
                _kill_group(child)
                try:
                    child.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    # A driver can keep a killed process blocked. Its inherited GPU lock remains held until it exits.
                    _LOGGER.warning("A killed export worker is still blocked in the operating system.")

    def _merge(self, reference: ArtifactRef, raw: bytes, manifest: ModelArtifactManifest, store: ArtifactStore,
               work: Path, *, inherited: tuple[int, ...] = ()) -> Path:
        archive, _, _ = build_export(store, reference, raw, manifest)
        adapter, raw_file, merged = work / "adapter", work / "source.json", work / "merged"
        with archive:
            unpack_export(archive, adapter)
        raw_file.write_bytes(raw)
        command = [str(self.config.runtime_python), "-I", "-m", "modelforge.export_runtime"]
        arguments = [str(adapter), str(raw_file), str(merged)]
        for mode in ("merge", "verify"):
            code = self._command([*command, mode, *arguments], work, inherited=inherited)
            if code != 0:
                raise ExportBlocked({
                    20: "The exact training base isn't in this runtime’s local cache. Restore it and retry.",
                    21: "The saved adapter or tokenizer doesn't match its training recipe.",
                    22: "Not enough system RAM for a dense CPU export. Free RAM or use the adapter ZIP.",
                    24: _UNSUPPORTED_BASE,
                    25: "The standalone model failed strict verification. No export was published; use the adapter ZIP.",
                    26: "Not enough disk space for the dense weights and temporary export. Free space or use the adapter ZIP.",
                    -9: "The CPU export process was stopped. Check system RAM and use the adapter ZIP if this model is too large.",
                }.get(code, "The locked runtime couldn't export this model as a standalone dense checkpoint. Use the adapter ZIP."))
            if mode == "merge":
                _merged_files(merged)
        return merged

    def _archive(self, folder: Path, destination: Path, raw: bytes) -> None:
        with ZipFile(destination, "x", compression=ZIP_STORED) as archive:
            archive.writestr("modelforge-source.json", raw)
            for path in _merged_files(folder):
                with _open_regular(path) as source, archive.open(f"model/{path.name}", "w", force_zip64=True) as dest:
                    copyfileobj(source, dest, length=1024 * 1024)

    def _convert(self, folder: Path, work: Path, *, inherited: tuple[int, ...] = ()) -> None:
        f16, quantized = work / "f16.gguf", work / "model.gguf"
        if self._command([str(self.config.converter_python), str(self.config.converter), str(folder),
                          "--outfile", str(f16), "--outtype", "f16"], work, inherited=inherited) != 0:
            raise ExportBlocked("llama.cpp couldn't convert this model. Check its dependencies and architecture support.")
        with _open_regular(f16) as handle:
            if handle.read(4) != b"GGUF":
                raise ExportBlocked("llama.cpp did not produce a GGUF file.")
        if self._command([str(self.config.quantizer), str(f16), str(quantized), "Q4_K_M"], work, inherited=inherited) != 0:
            raise ExportBlocked("llama.cpp couldn't quantize this model to GGUF Q4_K_M.")
        with _open_regular(quantized) as handle:
            _gguf_ref(handle)

    def download(self, reference: ArtifactRef, target: Literal["merged", "gguf"]) -> tuple[BinaryIO, int, str]:
        try:
            path = self._checked_path(reference, target)
            # Pin one committed directory during repair so the record and payload
            # cannot come from different directory generations.
            folder = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                expected = self._read_checksum(Path(path.name), dir_fd=folder)
                handle = _open_regular(Path(path.name), dir_fd=folder)
            finally:
                os.close(folder)
        except FileNotFoundError:
            raise ExportBlocked("This export is not ready. Build it first, then download it.") from None
        except (OSError, ValueError):
            raise self._damaged(reference, target) from None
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
