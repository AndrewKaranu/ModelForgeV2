"""Run the unchanged E3 diagnostic again, with G11's 64-token limit for the product-style replies.

    HF_HUB_OFFLINE=1 RUNTIME_PYTHON -P e3_limit.py SESSION MANIFEST_SHA256 MANIFEST_SIZE > e3-limit.json

E3's base replies differed from G11's on some rows. The product allows 256 new tokens instead of 64, and
generates before the adapter is attached. This changes only the limit, which separates the two causes.
"""

import importlib.util
import sys
from pathlib import Path

from modelforge.dataset_contracts import ArtifactRef

spec = importlib.util.spec_from_file_location("e3_diagnostic", Path(__file__).with_name("e3_diagnostic.py"))
e3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e3)
e3.PRODUCT_TOKENS = e3.G11_TOKENS
e3.main(Path(sys.argv[1]), ArtifactRef(sha256=sys.argv[2], size_bytes=int(sys.argv[3])), Path(sys.argv[1]) / "src")
