"""Local writes for private data files."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_new_private_file(path: Path, payload: bytes) -> None:
    """Publish a complete owner-only file without replacing an existing path."""
    with NamedTemporaryFile(dir=path.parent) as temporary:
        temporary.write(payload)
        temporary.flush()
        os.link(temporary.name, path)
