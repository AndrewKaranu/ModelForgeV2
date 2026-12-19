"""Release-bundle prototype for #69: build and verify a self-contained, hash-pinned runtime input set.

The developer workflow stays editable (`runtimes/unsloth` points `modelforge` at the checkout). A release bundle is a
separate directory holding a prebuilt ModelForge wheel and a release-only manifest and lock that name that wheel by
path and sha256 instead of the checkout. Nothing here installs, downloads, runs uv or any other process, or reads the
network. It only reads files you point it at, and `build_bundle` writes only inside a new output directory.

Trust model. A bundle's own `release-bundle.json` hashes prove only that its files agree with each other: whoever can
rewrite the files can rewrite the hashes. Authenticity therefore comes from a digest of `release-bundle.json` that the
caller obtains through a separate trusted channel and passes in. Without it nothing here verifies or stages a bundle.
What this does NOT pin (deferred, see the task doc): the wheel's own `Requires-Dist` ranges against the locked
versions, the wheel's build toolchain and source commit, the uv binary and the managed Python, and who publishes the
trusted digest. A clean result means "consistent with the trusted manifest", not "reproducible" or "safe to run".

Not wired to any route. `installer_plan` returns data (argv and a complete environment) for a future installer and
never executes it.
"""

import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import stat
import sys
import tempfile
import tomllib
import zipfile
import zlib
from dataclasses import dataclass, field
from email.parser import Parser
from itertools import islice
from pathlib import Path, PurePosixPath

SCHEMA = 1
PYTHON_SERIES = "3.12"
PYTHON_REQUIRES = "==3.12.*"
# uv writes the lock's markers in this order and keeps the manifest's `environments` as the author wrote it.
PLATFORM_MARKER = "platform_machine == 'x86_64' and sys_platform == 'linux'"
MANIFEST_MARKER = "sys_platform == 'linux' and platform_machine == 'x86_64'"
REGISTRY = "https://pypi.org/simple"
PROJECT = "modelforge"
BUNDLE_MANIFEST = "release-bundle.json"
BUNDLE_FILES = ("pyproject.toml", "uv.lock", ".python-version")
WHEEL_DIR = "wheels"
UV_SETTINGS = {"package", "environments", "python-preference", "sources"}

MAX_WHEEL_MEMBERS = 5000
MAX_WHEEL_UNPACKED = 64 * 1024 * 1024
MAX_TEXT = 8 * 1024 * 1024
MAX_WHEEL_FILE = 256 * 1024 * 1024
LOCK_FILE_PREFIX = "https://files.pythonhosted.org/packages/"
WHEEL_REL = re.compile(r"^wheels/[A-Za-z0-9][A-Za-z0-9_.+!-]*\.whl$")
SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
# A direct dependency is pinned only as `name==exact.version` (extras and a marker allowed): no wildcard, range or URL.
_EXACT_PIN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,\s-]*\])?\s*==\s*[0-9][A-Za-z0-9.!+_-]*\s*(;[^;]*)?$")
RECORD_KEYS = {"schema", "project", "version", "python", "platform", "wheel", "files"}

_WHEEL_NAME = re.compile(
    r"^(?P<name>[A-Za-z0-9][A-Za-z0-9_.]*)-(?P<version>[A-Za-z0-9_.!+]+)(?:-(?P<build>\d[^-]*))?"
    r"-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)
_REQ_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


class BundleError(Exception):
    """The bundle can't be built, or a file is too broken to inspect."""


@dataclass(frozen=True)
class Finding:
    code: str
    message: str


@dataclass(frozen=True)
class WheelFacts:
    filename: str
    name: str
    version: str
    requires_python: str
    requires: tuple[str, ...]  # normalized names of unconditional-extra-free dependencies
    sha256: str
    size: int


@dataclass(frozen=True)
class InstallerPlan:
    argv: tuple[str, ...]
    env: dict[str, str]  # the whole environment for the child; never merged with the caller's
    venv: str
    uv_cache: str
    python_dir: str
    staged_bundle: str


@dataclass(frozen=True)
class _PreparedBundle:
    staged_bundle: Path
    manifest_sha256: str
    plan: InstallerPlan


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def _read_text(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise BundleError(f"{path.name} is not a regular file")
    if path.stat().st_size > MAX_TEXT:
        raise BundleError(f"{path.name} is too large")
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise BundleError(f"{path.name} is not UTF-8 text") from error


def _read_bytes(path: Path, limit: int) -> bytes:
    """One read of a regular, non-link file. These bytes are what every later check and copy must use."""
    if path.is_symlink() or not path.is_file():
        raise BundleError(f"{path.name} is not a regular file")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise BundleError(f"{path.name} is not a regular file")
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise BundleError(f"{path.name} is too large")
    return data


def _decode(data: bytes, label: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise BundleError(f"{label} is not UTF-8 text") from error


def _toml(text: str, label: str) -> dict:
    try:
        return tomllib.loads(text)
    except (tomllib.TOMLDecodeError, RecursionError) as error:
        raise BundleError(f"{label} is not valid TOML") from error


# --- the wheel ------------------------------------------------------------------------------------------------------


def inspect_wheel(path: Path) -> tuple[WheelFacts, list[Finding]]:
    """Read a wheel file once and inspect those bytes. See `inspect_wheel_bytes`."""
    return inspect_wheel_bytes(_read_bytes(path, MAX_WHEEL_FILE), path.name)


def inspect_wheel_bytes(data: bytes, filename: str) -> tuple[WheelFacts, list[Finding]]:
    """Read a wheel as data. Never imports or runs it. Findings are structural problems; BundleError means unreadable.

    A corrupt archive (bad zip, bad CRC, truncated or unsupported compression, encrypted member, bad text) is expected
    input and raises BundleError, never a raw zipfile, zlib or decode error.
    """
    try:
        return _inspect_wheel_bytes(data, filename)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError,
            UnicodeDecodeError, OSError, ValueError, OverflowError, csv.Error) as error:
        raise BundleError(f"the wheel archive is corrupt or unsupported ({type(error).__name__})") from error


def _inspect_wheel_bytes(data: bytes, filename: str) -> tuple[WheelFacts, list[Finding]]:
    findings: list[Finding] = []
    match = _WHEEL_NAME.match(filename)
    if not match:
        raise BundleError("the wheel's file name is not a valid wheel name")
    if match["abi"] != "none" or match["plat"] != "any" or not match["py"].startswith("py"):
        findings.append(Finding("wheel_not_pure", "The ModelForge wheel must be pure Python (py3-none-any)."))
    sha, size = hashlib.sha256(data).hexdigest(), len(data)
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        names = [info.filename for info in infos]
        if len(infos) > MAX_WHEEL_MEMBERS or sum(info.file_size for info in infos) > MAX_WHEEL_UNPACKED:
            raise BundleError("the wheel is larger than this prototype will inspect")
        if len(set(names)) != len(names):
            findings.append(Finding("wheel_duplicate_member", "The wheel lists the same file twice."))
        for info in infos:
            parts = PurePosixPath(info.filename).parts
            mode = info.external_attr >> 16
            if info.filename.startswith("/") or "\\" in info.filename or ".." in parts or re.match(r"[A-Za-z]:", info.filename):
                findings.append(Finding("wheel_unsafe_path", "The wheel holds a path that could leave its folder."))
            if stat.S_ISLNK(mode):
                findings.append(Finding("wheel_symlink", "The wheel holds a symbolic link."))
        dist_infos = sorted({n.split("/", 1)[0] for n in names if n.split("/", 1)[0].endswith(".dist-info")})
        if len(dist_infos) != 1:
            raise BundleError("the wheel must hold exactly one .dist-info folder")
        dist = dist_infos[0]
        try:
            metadata = Parser().parsestr(archive.read(f"{dist}/METADATA").decode("utf-8"))
            wheel_file = Parser().parsestr(archive.read(f"{dist}/WHEEL").decode("utf-8"))
            record_text = archive.read(f"{dist}/RECORD").decode("utf-8")
        except KeyError as error:
            raise BundleError("the wheel is missing METADATA, WHEEL or RECORD") from error
        name, version = metadata.get("Name", ""), metadata.get("Version", "")
        if normalize(name) != normalize(match["name"]) or version != match["version"]:
            findings.append(Finding("wheel_name_mismatch", "The wheel's METADATA disagrees with its file name."))
        if wheel_file.get("Root-Is-Purelib", "").lower() != "true":
            findings.append(Finding("wheel_not_pure", "The ModelForge wheel must be pure Python (py3-none-any)."))
        recorded: dict[str, tuple[str, str]] = {}
        for row in csv.reader(io.StringIO(record_text)):
            if len(row) == 3 and row[0]:
                recorded[row[0]] = (row[1], row[2])
        for info in infos:
            if info.is_dir() or info.filename == f"{dist}/RECORD":
                continue
            entry = recorded.get(info.filename)
            if entry is None or not entry[0]:
                findings.append(Finding("wheel_unrecorded_file", f"{info.filename} is not hashed in RECORD."))
            elif entry[0] != _record_hash(archive.read(info)):
                findings.append(Finding("wheel_record_mismatch", f"{info.filename} does not match its RECORD hash."))
        for recorded_name in recorded:
            if recorded_name != f"{dist}/RECORD" and recorded_name not in names:
                findings.append(Finding("wheel_record_extra", f"RECORD lists {recorded_name}, which is missing."))
        if f"{PROJECT}/__init__.py" not in names:
            findings.append(Finding("wheel_no_package", "The wheel doesn't contain the modelforge package."))
        requires = []
        for requirement in metadata.get_all("Requires-Dist") or ():
            if re.search(r"extra\s*==", requirement.partition(";")[2]):
                continue
            found = _REQ_NAME.match(requirement)
            if found:
                requires.append(normalize(found[1]))
    facts = WheelFacts(
        filename=filename, name=normalize(name), version=version,
        requires_python=(metadata.get("Requires-Python") or "").strip(), requires=tuple(sorted(set(requires))),
        sha256=sha, size=size,
    )
    if facts.name != PROJECT:
        findings.append(Finding("wheel_wrong_project", "The wheel is not the modelforge project."))
    return facts, findings


# --- the manifest and lock ------------------------------------------------------------------------------------------


def manifest_findings(pyproject_text: str, wheel: WheelFacts) -> list[Finding]:
    """A release manifest names the wheel by bundle-relative path, never the checkout, and is not editable."""
    data = _toml(pyproject_text, "pyproject.toml")
    out: list[Finding] = []
    tool = data.get("tool", {})
    project, uv = data.get("project", {}), tool.get("uv", {}) if isinstance(tool, dict) else None
    sources = uv.get("sources", {}) if isinstance(uv, dict) else None
    dependencies = project.get("dependencies", []) if isinstance(project, dict) else None
    if (
        not isinstance(project, dict) or not isinstance(uv, dict) or not isinstance(sources, dict)
        or not isinstance(dependencies, list) or not all(isinstance(d, str) for d in dependencies)
        or not isinstance(project.get("optional-dependencies", {}), dict)
        or not isinstance(data.get("dependency-groups", {}), dict)
    ):  # fail closed: a wrong table shape is a finding, never a crash or a pass
        return [Finding("manifest_shape", "pyproject.toml has a project, tool.uv, sources or dependencies entry of the wrong type.")]
    if project.get("requires-python") != ">=3.12,<3.13":
        out.append(Finding("manifest_python", "The release manifest must require Python >=3.12,<3.13."))
    if uv.get("package") is not False:
        out.append(Finding("manifest_package", "The release runtime must not be built as a package (package = false)."))
    if uv.get("environments") != [MANIFEST_MARKER]:
        out.append(Finding("manifest_environment", "The release manifest must target Linux x86_64 only."))
    if uv.get("python-preference") != "only-managed":
        out.append(Finding("manifest_python_preference", "The release manifest must keep python-preference only-managed."))
    if sum(1 for d in dependencies if d.strip() == PROJECT) != 1:
        out.append(Finding("manifest_no_modelforge", "The release manifest must depend on exactly a bare modelforge (its source is the wheel)."))
    for entry in dependencies:
        if entry.strip() != PROJECT and not _EXACT_PIN.match(entry):
            # Wildcards (==1.*), ranges, URLs and bare names would let the resolver choose; only name==exact is a pin.
            out.append(Finding("manifest_unpinned", f"{entry} is not an exact name==version pin."))
    source = sources.get(PROJECT)
    expected = f"{WHEEL_DIR}/{wheel.filename}"
    if source != {"path": expected}:
        out.append(Finding("manifest_source", f"modelforge must come from exactly {{ path = \"{expected}\" }}, not the checkout."))
    unknown = sorted(set(uv) - UV_SETTINGS)
    if unknown:  # index, find-links, no-binary and the like could change where or how packages come from
        out.append(Finding("manifest_uv_setting", f"The release manifest has uv settings this verifier doesn't allow: {', '.join(unknown)}."))
    other = [name for name in sources if normalize(name) != PROJECT]
    if other:
        out.append(Finding("manifest_other_source", "The release manifest must not redirect other packages."))
    if data.get("dependency-groups") or project.get("optional-dependencies"):
        out.append(Finding("manifest_groups", "The release manifest must not carry dependency groups."))
    return out


def _dict_list(value, allow_missing=True) -> bool:
    return (value is None and allow_missing) or (isinstance(value, list) and all(isinstance(v, dict) for v in value))


def _lock_shape_ok(lock: dict) -> bool:
    """Every table and array the checks below index into has the type they assume."""
    packages = lock.get("package")
    if not _dict_list(packages, allow_missing=False):
        return False
    for package in packages:
        metadata = package.get("metadata")
        if not isinstance(package.get("name"), str) or not isinstance(package.get("version", ""), str):
            return False
        if not (isinstance(package.get("source"), dict) or "source" not in package):
            return False
        if not (_dict_list(package.get("wheels")) and _dict_list(package.get("dependencies"))):
            return False
        if not (package.get("sdist") is None or isinstance(package.get("sdist"), dict)):
            return False
        if not (metadata is None or (isinstance(metadata, dict) and _dict_list(metadata.get("requires-dist")))):
            return False
    return True


def lock_findings(lock_text: str, wheel: WheelFacts) -> list[Finding]:
    """Every package is hash-pinned; modelforge is the bundled wheel; nothing points at a directory, git or an editable."""
    lock = _toml(lock_text, "uv.lock")
    out: list[Finding] = []
    if not _lock_shape_ok(lock):  # fail closed on a wrong table shape instead of crashing or skipping the checks
        return [Finding("lock_shape", "uv.lock has a package, source, wheels, dependencies or metadata entry of the wrong type.")]
    if lock.get("version") != 1:
        out.append(Finding("lock_version", "The lock's format version is not one this verifier knows."))
    if lock.get("requires-python") != PYTHON_REQUIRES:
        out.append(Finding("lock_python", f"The lock must require python {PYTHON_REQUIRES}."))
    for key in ("resolution-markers", "supported-markers"):
        if lock.get(key) != [PLATFORM_MARKER]:
            out.append(Finding("lock_environment", f"The lock's {key} must be Linux x86_64 only."))
    packages = lock.get("package", [])
    seen: set[str] = set()
    ours = []
    roots = 0
    expected = f"{WHEEL_DIR}/{wheel.filename}"
    for package in packages:
        name = normalize(str(package.get("name", "")))
        source = package.get("source")
        if name in seen:
            out.append(Finding("lock_duplicate", f"{name} appears twice in the lock."))
        seen.add(name)
        if not isinstance(source, dict):
            out.append(Finding("lock_source", f"{name} has no readable source."))
            continue
        if name == PROJECT:
            ours.append(package)
            continue
        if source == {"virtual": "."}:
            roots += 1
            required = [e for e in (package.get("metadata") or {}).get("requires-dist") or () if normalize(str(e.get("name", ""))) == PROJECT]
            # Fail closed: the root must name the wheel exactly once, by path and nothing else.
            if len(required) != 1 or set(required[0]) != {"name", "path"} or required[0].get("path") != expected:
                out.append(Finding("lock_root_modelforge", "The runtime root must require the bundled wheel by path."))
            continue
        if source.get("registry") != REGISTRY or len(source) != 1:
            out.append(Finding("lock_source", f"{name} must come from the {REGISTRY} registry."))
            continue
        files = list(package.get("wheels") or ()) + ([package["sdist"]] if "sdist" in package else [])
        if not files:
            out.append(Finding("lock_no_files", f"{name} has no locked files."))
        for entry in files:
            url, digest = str(entry.get("url", "")), str(entry.get("hash", ""))
            if not url.startswith(LOCK_FILE_PREFIX) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                out.append(Finding("lock_unhashed", f"{name} has a file without a {LOCK_FILE_PREFIX} URL and sha256 hash."))
                break
    if roots != 1:
        out.append(Finding("lock_root", "The lock must hold exactly one virtual runtime root."))
    if len(ours) != 1:
        out.append(Finding("lock_modelforge", "The lock must hold exactly one modelforge package."))
        return out
    package = ours[0]
    if package.get("source") != {"path": expected}:
        out.append(Finding("lock_modelforge_source", f"modelforge must be locked as exactly {{ path = \"{expected}\" }}."))
    if package.get("version") != wheel.version:
        out.append(Finding("lock_modelforge_version", "The locked modelforge version is not the wheel's version."))
    entries = package.get("wheels") or []
    if len(entries) != 1 or entries[0].get("filename") != wheel.filename:
        out.append(Finding("lock_modelforge_wheel", "modelforge must list exactly the bundled wheel."))
    else:
        if set(entries[0]) != {"filename", "hash", "size"}:
            out.append(Finding("lock_modelforge_wheel", "The modelforge wheel entry must hold only filename, hash and size."))
        if entries[0].get("hash") != f"sha256:{wheel.sha256}":
            out.append(Finding("lock_modelforge_hash", "The locked modelforge hash is not the bundled wheel's sha256."))
        if entries[0].get("size") != wheel.size:
            out.append(Finding("lock_modelforge_size", "The locked modelforge size is not the bundled wheel's size."))
    if "sdist" in package:
        out.append(Finding("lock_modelforge_extra", "The modelforge entry must not carry an sdist."))
    metadata = package.get("metadata")
    if metadata is not None or wheel.requires:
        metadata = metadata or {}
        # uv's own check compares this table with the wheel's Requires-Dist: production requirements only, no groups.
        names = sorted(normalize(str(e.get("name", ""))) for e in metadata.get("requires-dist") or ())
        if set(metadata) != {"requires-dist"} or names != sorted(set(wheel.requires)):
            out.append(Finding("lock_modelforge_metadata", "The modelforge metadata must be requires-dist naming exactly the wheel's requirements."))
    locked_deps = {normalize(str(d.get("name", ""))) for d in package.get("dependencies") or ()}
    if locked_deps != set(wheel.requires):
        out.append(Finding("lock_modelforge_deps", "The locked modelforge dependencies differ from the wheel's."))
    missing = sorted(d for d in locked_deps if d not in seen)
    if missing:
        out.append(Finding("lock_dependency_missing", f"Locked but absent from the lock: {', '.join(missing)}."))
    return out


def derive_release_manifest(dev_pyproject: str, wheel: WheelFacts) -> str:
    """Text edit of the developer runtime manifest: only the modelforge source line changes."""
    line = re.compile(r'^modelforge = \{ path = "\.\./\.\.", editable = true \}$', re.MULTILINE)
    if len(line.findall(dev_pyproject)) != 1:
        raise BundleError("the developer runtime manifest doesn't have the one editable modelforge source this expects")
    return line.sub(f'modelforge = {{ path = "{WHEEL_DIR}/{wheel.filename}" }}', dev_pyproject)


def derive_release_lock(dev_lock: str, wheel: WheelFacts) -> str:
    """Text edit of the developer runtime lock: swap two editable references for the wheel. A candidate, not proof.

    Only `uv sync --locked` on Linux can say uv accepts the result (see the task doc), so this stays a candidate.
    """
    path = f"{WHEEL_DIR}/{wheel.filename}"
    block = re.compile(
        r'\[\[package\]\]\nname = "modelforge"\nversion = "[^"]+"\nsource = \{ editable = "[^"]*" \}\n'
        r"(?P<deps>dependencies = \[\n(?:    .*\n)*?\]\n)\n(?P<meta>(?:\[package\.metadata[^\n]*\]\n(?:.*\n)*?\n)*?)(?=\[\[package\]\])"
    )
    if len(block.findall(dev_lock)) != 1:
        raise BundleError("the developer runtime lock doesn't have the one editable modelforge entry this expects")
    head = f'[[package]]\nname = "modelforge"\nversion = "{wheel.version}"\nsource = {{ path = "{path}" }}\n'
    wheels = f'wheels = [\n    {{ filename = "{wheel.filename}", hash = "sha256:{wheel.sha256}", size = {wheel.size} }},\n]\n\n'

    def replace(match: re.Match) -> str:
        # uv records the wheel's production requirements as [package.metadata] and `lock --check` compares them with the
        # wheel, so keep that table. Dependency groups (requires-dev) aren't in the wheel; omit them.
        meta = re.search(r"^\[package\.metadata\]\n(?:.*\n)*?\n", match["meta"], re.MULTILINE)
        return head + match["deps"] + wheels + (meta[0] if meta else "")

    out = block.sub(replace, dev_lock)
    root = re.compile(r'\{ name = "modelforge", editable = "[^"]*" \},')
    if len(root.findall(out)) != 1:
        raise BundleError("the developer runtime lock doesn't have the one editable requirement this expects")
    return root.sub(f'{{ name = "modelforge", path = "{path}" }},', out)


# --- the bundle -----------------------------------------------------------------------------------------------------


def _specifier_set(value: str) -> frozenset[str]:
    """A Requires-Python value as its set of clauses. Build tools reorder clauses (">=3.12,<3.13" becomes "<3.13,>=3.12")
    and respace them, so order, spacing and duplicates don't count. The clauses themselves are compared as written."""
    return frozenset(clause for clause in re.sub(r"\s+", "", value).split(",") if clause)


def _check_against_checkout(root_pyproject: str, wheel: WheelFacts) -> list[Finding]:
    """Catch a stale wheel: it must match the checkout's declared name, version, Python and dependency names."""
    project = _toml(root_pyproject, "pyproject.toml").get("project", {})
    dependencies = project.get("dependencies", []) if isinstance(project, dict) else None
    if not isinstance(dependencies, list) or not all(isinstance(d, str) for d in dependencies):
        raise BundleError("the checkout's pyproject.toml has a project or dependencies entry of the wrong type")
    out = []
    if normalize(str(project.get("name", ""))) != wheel.name or project.get("version") != wheel.version:
        out.append(Finding("wheel_stale", "The wheel's name or version differs from the checkout's pyproject.toml."))
    if _specifier_set(str(project.get("requires-python") or "")) != _specifier_set(wheel.requires_python):
        out.append(Finding("wheel_python", "The wheel's Requires-Python differs from the checkout's."))
    declared = {normalize(m[1]) for d in dependencies if (m := _REQ_NAME.match(d))}
    if declared != set(wheel.requires):
        out.append(Finding("wheel_dependencies", "The wheel's dependencies differ from the checkout's pyproject.toml."))
    return out


@dataclass(frozen=True)
class BuildResult:
    manifest_sha256: str  # sha256 of release-bundle.json. It is the trust anchor: publish it through a separate channel.
    findings: list[Finding]


def build_bundle(wheel_path: Path, root_pyproject: Path, runtime_dir: Path, out_dir: Path) -> BuildResult:
    """Write a new bundle directory. Refuses an existing `out_dir`. Returns the manifest digest and the verifier's findings.

    The findings only say the bundle just written is self-consistent against the digest returned with them. That digest
    is only an authenticity anchor once someone other than the bundle's carrier vouches for it.
    """
    wheel_bytes = _read_bytes(wheel_path, MAX_WHEEL_FILE)  # read once: the bytes inspected are the bytes written
    wheel, wheel_findings = inspect_wheel_bytes(wheel_bytes, wheel_path.name)
    if wheel_findings:
        raise BundleError("the wheel failed inspection: " + "; ".join(f.message for f in wheel_findings))
    stale = _check_against_checkout(_read_text(root_pyproject), wheel)
    if stale:
        raise BundleError("; ".join(f.message for f in stale))
    manifest = derive_release_manifest(_read_text(runtime_dir / "pyproject.toml"), wheel)
    lock = derive_release_lock(_read_text(runtime_dir / "uv.lock"), wheel)
    python_version = _read_text(runtime_dir / ".python-version")
    out_dir.mkdir(parents=True, exist_ok=False)  # refuses to reuse or overwrite
    (out_dir / WHEEL_DIR).mkdir()
    contents = {
        "pyproject.toml": manifest.encode(), "uv.lock": lock.encode(), ".python-version": python_version.encode(),
        f"{WHEEL_DIR}/{wheel.filename}": wheel_bytes,
    }
    for name, data in contents.items():
        with (out_dir / name).open("xb") as handle:
            handle.write(data)
    listing = {
        name: {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)} for name, data in sorted(contents.items())
    }
    record = {
        "schema": SCHEMA, "project": PROJECT, "version": wheel.version, "python": PYTHON_SERIES,
        "platform": "linux-x86_64", "wheel": f"{WHEEL_DIR}/{wheel.filename}", "files": listing,
    }
    manifest_bytes = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    with (out_dir / BUNDLE_MANIFEST).open("xb") as handle:
        handle.write(manifest_bytes)
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    return BuildResult(digest, verify_bundle(out_dir, digest))


@dataclass(frozen=True)
class Snapshot:
    """What a verification read, once. Later checks and any copy use these bytes, never the source files again."""

    manifest: bytes
    record: dict
    files: dict[str, bytes] = field(repr=False)


def _record_findings(record) -> list[Finding]:
    """The manifest is untrusted data even when its digest matched: check every key and value before using any of it."""
    bad = [Finding("bundle_manifest", f"{BUNDLE_MANIFEST} has an unknown shape.")]
    if not isinstance(record, dict) or set(record) != RECORD_KEYS or record["schema"] != SCHEMA:
        return bad
    wheel_rel, listed = record["wheel"], record["files"]
    if (
        record["project"] != PROJECT or record["python"] != PYTHON_SERIES or record["platform"] != "linux-x86_64"
        or not isinstance(record["version"], str) or not isinstance(listed, dict)
    ):
        return bad
    if not isinstance(wheel_rel, str) or not WHEEL_REL.fullmatch(wheel_rel) or not _WHEEL_NAME.match(wheel_rel.split("/", 1)[1]):
        return [Finding("bundle_manifest", "The wheel must be listed as wheels/<a valid wheel file name>.")]
    if set(listed) != {*BUNDLE_FILES, wheel_rel}:
        return [Finding("bundle_manifest", f"{BUNDLE_MANIFEST} must list exactly the manifest, lock, python version and one wheel.")]
    for entry in listed.values():
        if not (
            isinstance(entry, dict) and set(entry) == {"sha256", "size"} and isinstance(entry["sha256"], str)
            and SHA256_HEX.fullmatch(entry["sha256"]) and type(entry["size"]) is int and entry["size"] >= 0
        ):
            return [Finding("bundle_hash", f"A file entry in {BUNDLE_MANIFEST} is not exactly a sha256 and a size.")]
    return []


def _snapshot(root: Path, trusted_sha256: str) -> tuple[Snapshot | None, list[Finding]]:
    """Check the trust anchor first, then read every file of the fixed layout exactly once into memory."""
    if not isinstance(trusted_sha256, str) or not SHA256_HEX.fullmatch(trusted_sha256):
        return None, [Finding("trust_digest", "A trusted sha256 (64 lowercase hex digits) of release-bundle.json is required.")]
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        return None, [Finding("bundle_missing", "The bundle folder doesn't exist or is a link.")]
    try:
        raw = _read_bytes(root / BUNDLE_MANIFEST, MAX_TEXT)
    except (BundleError, OSError):
        return None, [Finding("bundle_manifest", f"{BUNDLE_MANIFEST} is missing or unreadable.")]
    if hashlib.sha256(raw).hexdigest() != trusted_sha256:
        # Its own hashes can't vouch for it: whoever rewrote the files could rewrite them too.
        return None, [Finding("bundle_untrusted", f"{BUNDLE_MANIFEST} does not match the trusted sha256.")]
    try:
        record = json.loads(_decode(raw, BUNDLE_MANIFEST))
    except (BundleError, ValueError, RecursionError):
        return None, [Finding("bundle_manifest", f"{BUNDLE_MANIFEST} is not valid JSON.")]
    shape = _record_findings(record)
    if shape:
        return None, shape
    if (root / WHEEL_DIR).is_symlink():
        return None, [Finding("bundle_symlink", f"{WHEEL_DIR} is a link.")]
    listed = record["files"]  # from here on only the keys of this validated copy are used as paths
    out: list[Finding] = []
    expected_root = {BUNDLE_MANIFEST, *BUNDLE_FILES, WHEEL_DIR}
    expected_wheels = {record["wheel"].split("/", 1)[1]}
    # The bundle format has a fixed layout. Never recurse into unexpected carrier directories.
    for folder, expected in ((root, expected_root), (root / WHEEL_DIR, expected_wheels)):
        try:
            with os.scandir(folder) as entries:
                actual = {entry.name: entry.is_symlink() for entry in islice(entries, len(expected) + 2)}
            if set(actual) - expected:
                out.append(Finding("bundle_unlisted", "The release bundle has unexpected entries."))
            if any(actual.values()):
                out.append(Finding("bundle_symlink", "The release bundle must not contain links."))
        except OSError:
            out.append(Finding("bundle_missing_file", "A release bundle directory is missing or unreadable."))
    files: dict[str, bytes] = {}
    for rel, entry in listed.items():
        try:
            data = _read_bytes(root / rel, MAX_WHEEL_FILE if rel == record["wheel"] else MAX_TEXT)
        except (BundleError, OSError):
            out.append(Finding("bundle_missing_file", f"{rel} is listed but missing or not a readable regular file."))
            continue
        if (hashlib.sha256(data).hexdigest(), len(data)) != (entry["sha256"], entry["size"]):
            out.append(Finding("bundle_hash", f"{rel} does not match its recorded sha256 and size."))
        files[rel] = data
    if out:
        return None, out
    return Snapshot(raw, record, files), []


def _check_snapshot(snapshot: Snapshot) -> list[Finding]:
    out: list[Finding] = []
    wheel_rel = snapshot.record["wheel"]
    try:
        wheel, findings = inspect_wheel_bytes(snapshot.files[wheel_rel], wheel_rel.split("/", 1)[1])
        out += findings
        if wheel.version != snapshot.record["version"]:
            out.append(Finding("bundle_version", f"{BUNDLE_MANIFEST} names a different version than the wheel."))
        out += manifest_findings(_decode(snapshot.files["pyproject.toml"], "pyproject.toml"), wheel)
        out += lock_findings(_decode(snapshot.files["uv.lock"], "uv.lock"), wheel)
        if _decode(snapshot.files[".python-version"], ".python-version").strip() != PYTHON_SERIES:
            out.append(Finding("bundle_python_version", f".python-version must be {PYTHON_SERIES}."))
    except BundleError as error:
        out.append(Finding("bundle_unreadable", str(error)))
    return out


def verify_bundle(root: Path, trusted_manifest_sha256: str) -> list[Finding]:
    """Check a bundle directory as data against a digest of release-bundle.json obtained from a separate trusted source.

    An empty list means the bundle matches that digest and is internally consistent. It does not mean uv accepts the
    lock, that the wheel's origin is known, or that the digest itself is genuine.
    """
    snapshot, findings = _snapshot(root, trusted_manifest_sha256)
    return findings if snapshot is None else _check_snapshot(snapshot)


def _write_file(path: Path, data: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(data)


def _discard(path: Path) -> None:
    """Remove a staging folder this module made. Links are unlinked, never followed."""
    if not path.exists() and not path.is_symlink():
        return
    for item in sorted(path.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        item.unlink() if item.is_symlink() or not item.is_dir() else item.rmdir()
    path.rmdir()


def stage_bundle(source: Path, destination: Path, trusted_manifest_sha256: str) -> list[Finding]:
    """Verify against the trusted digest, write the verified in-memory snapshot into a private folder, verify that copy,
    and only then move it to `destination`.

    The bytes written come from the one read that was hashed and checked, so changing the source during staging can't
    change what is staged. Any finding leaves nothing at `destination`. Raises FileExistsError if it already exists.
    The caller must exclusively own the destination parent through promotion. The existence check is not an atomic
    no-replace operation; a concurrent writer can create an empty directory that rename then replaces.
    """
    snapshot, findings = _snapshot(source, trusted_manifest_sha256)
    findings = findings or _check_snapshot(snapshot)
    if findings:
        return findings
    destination = Path(destination)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(str(destination))
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=destination.parent))  # mode 0700, never a caller-chosen name
    try:
        (staging / WHEEL_DIR).mkdir()
        for rel, data in {**snapshot.files, BUNDLE_MANIFEST: snapshot.manifest}.items():
            _write_file(staging / rel, data)
        findings = verify_bundle(staging, trusted_manifest_sha256)  # re-reads the copy: what was written is what is checked
        if findings:
            _discard(staging)
            return findings
        staging.rename(destination)
    except BaseException:
        _discard(staging)
        raise
    return []


def installer_plan(uv: Path, install_root: Path) -> InstallerPlan:
    """What a future installer would run, as data. Pure: reads no environment, touches no file, starts nothing.

    The final venv, uv's cache and uv's Python folder all sit under `install_root`, so a release install shares
    nothing with a developer checkout or with other projects' uv state. The child gets this environment only.
    """
    uv, install_root = Path(uv), Path(install_root)
    if not uv.is_absolute() or not install_root.is_absolute():
        raise BundleError("the uv path and install root must be absolute")
    bundle, venv = install_root / "bundle", install_root / "venv"
    cache, pythons = install_root / "uv-cache", install_root / "uv-python"
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(install_root / "home"),
        "UV_PROJECT_ENVIRONMENT": str(venv),
        "UV_CACHE_DIR": str(cache),
        "UV_PYTHON_INSTALL_DIR": str(pythons),
        "UV_PYTHON_PREFERENCE": "only-managed",
        "UV_LINK_MODE": "copy",
        "UV_NO_CONFIG": "1",
        "UV_NO_PROGRESS": "1",
    }
    argv = (
        str(uv), "sync", "--project", str(bundle), "--locked", "--no-config", "--no-editable", "--no-dev",
        "--no-build", "--python", PYTHON_SERIES,
    )
    return InstallerPlan(argv, env, str(venv), str(cache), str(pythons), str(bundle))


def _prepare_verified_bundle(
    source: Path,
    *,
    trusted_manifest_sha256: str,
    scratch_root: Path,
    uv: Path,
) -> _PreparedBundle:
    """Stage a bundle using a digest the caller obtained through a trusted channel.

    The caller creates a fresh, empty scratch directory, passes its absolute resolved path, and keeps it stable
    and exclusively owned throughout preparation and any later use. An empty directory alone cannot establish
    exclusive ownership. The caller owns its lifetime and cleanup. Only the verified bundle is staged here.
    Verification findings raise BundleError. The uv path is used only in the returned plan.
    """
    root = Path(scratch_root)
    plan = installer_plan(uv, root)
    if root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root:
        raise BundleError("the scratch root must be an existing directory at its resolved path")
    if any(root.iterdir()):
        raise FileExistsError(f"the scratch root must be empty: {root}")
    source = Path(source)
    if source.is_dir() and any(source.samefile(parent) for parent in root.parents):
        raise BundleError("the scratch root must be outside the source bundle")

    staged_bundle = Path(plan.staged_bundle)
    findings = stage_bundle(source, staged_bundle, trusted_manifest_sha256)
    if findings:
        raise BundleError("\n".join(f"{finding.code}: {finding.message}" for finding in findings))
    return _PreparedBundle(staged_bundle, trusted_manifest_sha256, plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -I -m modelforge.release_bundle")
    sub = parser.add_subparsers(dest="command", required=True)
    verify = sub.add_parser("verify", help="check a bundle folder against a trusted digest; reads files only")
    verify.add_argument("bundle", type=Path)
    verify.add_argument("--trusted-sha256", required=True, help="sha256 of release-bundle.json from a separate trusted channel")
    build = sub.add_parser("build", help="write a new bundle folder from a prebuilt wheel and the developer runtime")
    build.add_argument("--wheel", type=Path, required=True)
    build.add_argument("--pyproject", type=Path, default=Path("pyproject.toml"))
    build.add_argument("--runtime", type=Path, default=Path("runtimes/unsloth"))
    build.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            findings = verify_bundle(args.bundle, args.trusted_sha256)
        else:
            result = build_bundle(args.wheel, args.pyproject, args.runtime, args.out)
            findings = result.findings
            print(f"{BUNDLE_MANIFEST} sha256: {result.manifest_sha256}  (publish this through a separate trusted channel)")
    except (BundleError, OSError) as error:
        print(f"release bundle: {error}", file=sys.stderr)
        return 2
    for finding in findings:
        print(f"{finding.code}: {finding.message}", file=sys.stderr)
    print(
        "bundle matches the digest and is internally consistent (uv has not been asked; wheel origin and toolchain are not pinned)"
        if not findings else f"{len(findings)} finding(s)"
    )
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
