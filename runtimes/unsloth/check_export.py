"""Run the production adapter reload check on a downloaded ZIP in a fresh process.

From the locked Unsloth runtime: python -m check_export PATH_TO_ZIP
"""

import os
import sys
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, chdir, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

from modelforge.adapter_export import unpack_export
from modelforge.base_snapshot import BaseModelUnavailableError
from modelforge.chat_rendering import RecipeRefusedError
from modelforge.training_contracts import RunError
from modelforge.worker_protocol import CONFIG, MODEL, OUTBOX, RUNTIME, StageFailed, VerificationDone


class _ResultChannel:
    result: VerificationDone | None = None

    def send(self, message) -> None:
        if isinstance(message, VerificationDone):
            self.result = message


@contextmanager
def _quiet_runtime() -> Iterator[None]:
    """Keep library output and exception details out of the command's JSON protocol."""
    with open(os.devnull, "wb") as sink, ExitStack() as cleanup:
        for stdio in (sys.stdout, sys.stderr):
            stdio.flush()
            destination = stdio.fileno()
            saved = os.dup(destination)
            cleanup.callback(os.close, saved)
            cleanup.callback(os.dup2, saved, destination)
            os.dup2(sink.fileno(), destination)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()


def _failed(code: str, message: str) -> StageFailed:
    return StageFailed(error=RunError(code=code, message=message, retryable=False))


def _check(path: Path) -> VerificationDone | StageFailed:
    with TemporaryDirectory(prefix="modelforge-check-export-") as folder, chdir(folder):
        root = Path(folder)
        (root / OUTBOX).mkdir()
        saved = root / OUTBOX / MODEL
        try:
            manifest = unpack_export(path, saved)
        except FileNotFoundError:
            return _failed("artifact_invalid", "The ZIP could not be opened. Check the download path.")
        except (BadZipFile, EOFError, ValueError, NotImplementedError):
            return _failed("artifact_invalid", "The exported ZIP or its model files could not be verified. Download it again.")
        config = manifest.resolved_config
        (root / CONFIG).write_text(config.model_dump_json(), encoding="utf-8")
        (root / RUNTIME).write_text(manifest.runtime.model_dump_json(), encoding="utf-8")

        import sft_stage  # Offline flags are set before loading the worker and ML libraries.

        channel = _ResultChannel()
        try:
            sft_stage.verify(root, None, channel, rebuild_prompt_check=True)
        except (sft_stage.StageError, RecipeRefusedError) as error:
            code = error.error.code
            message = ("Use the recorded Unsloth runtime and a matching worker and precision."
                       if code == "worker_incompatible" else "The exported adapter did not pass the reload check.")
            return _failed(code, message)
        if channel.result is None:
            raise RuntimeError("Verification did not report a result.")
        actual, published = channel.result.verification, manifest.verification
        if actual.prompt_sha256 != published.prompt_sha256:
            return _failed("artifact_invalid", "The regenerated prompt hash differs from the publication record.")
        if actual.output_sha256 != published.output_sha256:
            return _failed("artifact_invalid", "The regenerated output hash differs from the publication record.")
        return channel.result


def main(arguments: Sequence[str]) -> int:
    if len(arguments) != 1:
        print("Usage: python -m check_export PATH_TO_ZIP", file=sys.stderr)
        return 2

    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      UNSLOTH_DISABLE_STATISTICS="1")
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    try:
        with _quiet_runtime():
            result = _check(Path(arguments[0]).absolute())
    except BaseModelUnavailableError:
        result = _failed("base_model_unavailable", "The pinned base is unavailable. Cache the exact revision and retry.")
    except Exception as error:
        oom = getattr(sys.modules.get("torch"), "OutOfMemoryError", ())
        if isinstance(error, oom):
            result = _failed("out_of_memory", "The GPU ran out of memory during reload. Free GPU memory and retry.")
        else:
            result = _failed("runtime_error", "Reload could not finish. Check the Unsloth runtime, local cache, and disk access.")

    print(result.model_dump_json())
    return 0 if isinstance(result, VerificationDone) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
