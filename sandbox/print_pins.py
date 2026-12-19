"""Print the exact library versions of THIS environment, in requirements format.

    python sandbox/print_pins.py > sandbox/requirements.sandbox.txt

Install exactly these in the E2B template so the model trained in the sandbox can be unpickled locally
(see docs/E2B_TEMPLATE.md). Run it with the same Python environment you use for `run_graph.py`."""
import sys
from importlib import metadata

# the libraries generated code is allowed to import (services/execution/code_validator.py)
for dist in ("pandas", "numpy", "scipy", "scikit-learn", "joblib"):
    try:
        print(f"{dist}=={metadata.version(dist)}")
    except metadata.PackageNotFoundError:
        print(f"# {dist} is not installed in this environment")
print(f"# python {'.'.join(map(str, sys.version_info[:3]))}")
