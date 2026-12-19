"""#69: the independently pinned release descriptor (`modelforge.release_binding`).

Pure bytes in, a frozen result out. No files, network, GPU or activation. The descriptor's digest is a caller-supplied
pin from the release authority; nothing here may learn it from either artifact or from disk.
"""

import ast
import hashlib
import inspect
import json
from unittest import TestCase

from modelforge import release_binding as rb
from modelforge.release_binding import BoundRelease, DescriptorError, bind_release, encode_descriptor

WHEEL = "wheels/modelforge-0.1.0-py3-none-any.whl"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def bundle_manifest(salt: str = "a") -> bytes:
    entry = lambda c: {"sha256": c * 64, "size": 1}  # noqa: E731
    record = {
        "schema": 1, "project": "modelforge", "version": "0.1.0", "python": "3.12", "platform": "linux-x86_64", "wheel": WHEEL,
        "files": {"pyproject.toml": entry(salt), "uv.lock": entry("b"), ".python-version": entry("c"), WHEEL: entry("d")},
    }
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


def payload_manifest(bundle_sha: str, stage: str = "1") -> bytes:
    ref = lambda c: {"sha256": c * 64, "size_bytes": 3}  # noqa: E731
    files = {"uv.lock": ref("2"), "sft_stage.py": ref(stage), "eval_stage.py": ref("4"), "recipes/r.json": ref("5")}
    record = {"schema": 1, "bundle_manifest_sha256": bundle_sha, "files": files}
    return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()


class Release:
    """A consistent release: bundle manifest, payload manifest, descriptor, and the pin an authority would publish."""

    def __init__(self):
        self.bundle = bundle_manifest()
        self.payload = payload_manifest(sha(self.bundle))
        self.descriptor = encode_descriptor(sha(self.bundle), sha(self.payload))
        self.pin = sha(self.descriptor)

    def bind(self, **kw):
        args = dict(descriptor=self.descriptor, trusted_descriptor_sha256=self.pin, bundle_manifest=self.bundle, payload_manifest=self.payload)
        args.update(kw)
        return bind_release(**args)


class BindTests(TestCase):
    def test_consistent_release_binds_and_reports_exact_digests(self):
        r = Release()
        bound = r.bind()
        self.assertEqual(bound, BoundRelease(sha(r.bundle), sha(r.payload), r.pin))
        self.assertEqual(r.bind(), bound)  # pure and repeatable
        self.assertEqual({f for f in BoundRelease.__dataclass_fields__}, {"bundle_manifest_sha256", "payload_manifest_sha256", "descriptor_sha256"})

    def test_descriptor_has_fixed_fields_and_one_canonical_encoding(self):
        r = Release()
        self.assertEqual(set(json.loads(r.descriptor)), {"schema", "bundle_manifest_sha256", "payload_manifest_sha256"})
        self.assertEqual(r.descriptor, encode_descriptor(sha(r.bundle), sha(r.payload)))


class SubstitutionTests(TestCase):
    def test_substituting_the_payload_manifest_is_refused(self):
        r = Release()
        other = payload_manifest(sha(r.bundle), stage="9")  # valid, same bundle, different content
        self.assertNotEqual(sha(other), sha(r.payload))
        with self.assertRaisesRegex(DescriptorError, "payload"):
            r.bind(payload_manifest=other)

    def test_substituting_the_bundle_manifest_is_refused(self):
        r = Release()
        other = bundle_manifest("e")
        with self.assertRaisesRegex(DescriptorError, "bundle"):
            r.bind(bundle_manifest=other)

    def test_a_payload_that_names_another_bundle_is_refused_even_if_the_descriptor_pins_it(self):
        r = Release()
        payload = payload_manifest("f" * 64)  # internally valid but built for a different bundle
        descriptor = encode_descriptor(sha(r.bundle), sha(payload))
        with self.assertRaisesRegex(DescriptorError, "different bundle"):
            r.bind(descriptor=descriptor, trusted_descriptor_sha256=sha(descriptor), payload_manifest=payload)

    def test_a_fully_forged_consistent_triple_is_refused_without_the_authority_pin(self):
        r = Release()
        bundle = bundle_manifest("e")
        payload = payload_manifest(sha(bundle), stage="9")
        forged = encode_descriptor(sha(bundle), sha(payload))  # self-consistent: every on-disk hash agrees
        with self.assertRaisesRegex(DescriptorError, "pin"):
            bind_release(forged, r.pin, bundle, payload)
        self.assertIsInstance(bind_release(forged, sha(forged), bundle, payload), BoundRelease)  # only the pin decides

    def test_swapping_the_two_manifests_is_refused(self):
        r = Release()
        with self.assertRaises(DescriptorError):
            r.bind(bundle_manifest=r.payload, payload_manifest=r.bundle)

    def test_pin_values_that_are_not_an_outside_sha256_are_refused(self):
        r = Release()
        for bad in (None, "", "A" * 64, "a" * 63, r.pin.upper(), b"x" * 64, 0):
            with self.subTest(pin=bad), self.assertRaises(DescriptorError):
                r.bind(trusted_descriptor_sha256=bad)
        for learned in (sha(r.bundle), sha(r.payload)):  # a pin equal to an artifact digest was read from the artifacts
            with self.subTest(learned=learned), self.assertRaisesRegex(DescriptorError, "pin"):
                r.bind(trusted_descriptor_sha256=learned)


class DescriptorShapeTests(TestCase):
    def refused(self, raw: bytes, text: str = ""):
        r = Release()
        with self.assertRaisesRegex(DescriptorError, text):
            r.bind(descriptor=raw, trusted_descriptor_sha256=sha(raw))  # the pin is right: the shape alone must refuse

    def canonical(self, **edit):
        r = Release()
        record = {"schema": 1, "bundle_manifest_sha256": sha(r.bundle), "payload_manifest_sha256": sha(r.payload)}
        record.update(edit)
        return (json.dumps(record, indent=2, sort_keys=True) + "\n").encode()

    def test_unknown_missing_or_extra_fields_are_refused(self):
        r = Release()
        good = json.loads(r.descriptor)
        for label, record in {
            "extra": {**good, "activate": True}, "missing": {k: v for k, v in good.items() if k != "schema"},
            "renamed": {"schema": 1, "bundle": good["bundle_manifest_sha256"], "payload_manifest_sha256": good["payload_manifest_sha256"]},
        }.items():
            with self.subTest(label):
                self.refused((json.dumps(record, indent=2, sort_keys=True) + "\n").encode(), "shape")

    def test_wrong_types_and_digest_forms_are_refused(self):
        for label, edit in {
            "bool schema": {"schema": True}, "float schema": {"schema": 1.0}, "schema 2": {"schema": 2}, "string schema": {"schema": "1"},
            "upper digest": {"bundle_manifest_sha256": "A" * 64}, "short digest": {"payload_manifest_sha256": "a" * 63},
            "null digest": {"bundle_manifest_sha256": None}, "list digest": {"payload_manifest_sha256": ["a" * 64]},
        }.items():
            with self.subTest(label):
                self.refused(self.canonical(**edit))

    def test_equal_digests_are_an_inconsistent_combination(self):
        self.refused(self.canonical(bundle_manifest_sha256="a" * 64, payload_manifest_sha256="a" * 64), "inconsistent")

    def test_duplicate_keys_nonfinite_numbers_and_non_object_json_are_refused(self):
        r = Release()
        b, p = sha(r.bundle), sha(r.payload)
        self.refused(f'{{"schema": 1, "schema": 1, "bundle_manifest_sha256": "{b}", "payload_manifest_sha256": "{p}"}}\n'.encode(), "repeats")
        self.refused(f'{{"schema": NaN, "bundle_manifest_sha256": "{b}", "payload_manifest_sha256": "{p}"}}\n'.encode())
        for raw in (b"[]\n", b"null\n", b'"x"\n', b"", b"{", b"\xff\xfe", b"[" * 100000):
            with self.subTest(raw=raw[:8]):
                self.refused(raw)

    def test_only_the_one_canonical_encoding_is_accepted(self):
        r = Release()
        record = json.loads(r.descriptor)
        for label, raw in {
            "compact": json.dumps(record, sort_keys=True).encode(), "no newline": r.descriptor.rstrip(b"\n"),
            "crlf": r.descriptor.replace(b"\n", b"\r\n"), "unsorted": json.dumps(record, indent=2).encode() + b"\n",
            "bom": b"\xef\xbb\xbf" + r.descriptor, "escaped": r.descriptor.replace(b"schema", b"\\u0073chema"),
        }.items():
            if raw == r.descriptor:
                continue
            with self.subTest(label):
                self.refused(raw)

    def test_parse_is_bounded_before_hashing_or_parsing(self):
        r = Release()
        big = b" " * (rb.MAX_DESCRIPTOR_BYTES + 1)
        for kw in (
            dict(descriptor=big, trusted_descriptor_sha256=sha(big)), dict(bundle_manifest=b"x" * (rb.MAX_BUNDLE_MANIFEST_BYTES + 1)),
            dict(payload_manifest=b"x" * (rb.MAX_PAYLOAD_MANIFEST_BYTES + 1)),
        ):
            with self.subTest(kw=list(kw)), self.assertRaisesRegex(DescriptorError, "too large"):
                r.bind(**kw)
        for key in ("descriptor", "bundle_manifest", "payload_manifest"):
            with self.subTest(key=key), self.assertRaises(DescriptorError):
                r.bind(**{key: str(getattr(r, "descriptor" if key == "descriptor" else key.split("_")[0]), "utf-8")})


class BoundaryTests(TestCase):
    def test_module_does_no_io_and_has_no_activation_or_pin_discovery(self):
        source = inspect.getsource(rb)
        tree = ast.parse(source)
        imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module and not n.level}
        self.assertFalse(imported & {"os", "pathlib", "socket", "subprocess", "urllib", "http", "shutil", "tempfile", "io"}, imported)
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        self.assertFalse(names & {"open", "read_bytes", "read_text", "environ", "getenv", "Path", "activate", "activation", "load_training_setup"}, names)
        for fn in (bind_release,):
            self.assertNotIn("Path", str(inspect.signature(fn)))
            self.assertEqual(list(inspect.signature(fn).parameters), ["descriptor", "trusted_descriptor_sha256", "bundle_manifest", "payload_manifest"])

    def test_existing_artifacts_are_unchanged_in_schema(self):
        from modelforge import release_bundle, runtime_payload

        self.assertEqual(release_bundle.RECORD_KEYS, {"schema", "project", "version", "python", "platform", "wheel", "files"})
        self.assertEqual(runtime_payload.PAYLOAD_SCHEMA, 1)
