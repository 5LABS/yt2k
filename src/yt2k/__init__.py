"""yt2k -- YouTube video to a local, inspectable, retrieval-ready bundle.

Deliberately thin. Import the modules you need (`yt2k.types`, `yt2k.config`,
`yt2k.llm`, ...) rather than expecting names to be re-exported here: `cli.py`
imports every module, and a package that imports them all back would make the
dependency direction impossible to read.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

try:
    __version__ = _pkg_version("yt2k")
except PackageNotFoundError:  # pragma: no cover -- running from a source tree
    __version__ = "0.0.0+unknown"

#: The value written to `provenance.tool_version`. Recorded only (D21): changing
#: it never marks a bundle stale.
TOOL_VERSION = __version__

__all__ = ["TOOL_VERSION", "__version__"]
