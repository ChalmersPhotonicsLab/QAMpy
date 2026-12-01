"""Run by cibuildwheel against each built wheel: fail if the wheel did not get
a real version from git (setuptools-scm), e.g. because tags were not fetched."""
import sys

import qampy

v = qampy.__version__
print(f"qampy {v} from {qampy.__file__}")
if v == "unknown" or v.startswith("0.1.dev"):
    sys.exit(f"wheel has no proper version ({v!r}): were git tags available at build time?")
