#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
for path in (
    REPO_ROOT,
    REPO_ROOT / "hosts",
    REPO_ROOT / "integration",
):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def check_path(name: str, path: str, *, directory: bool) -> bool:
    value = Path(path).expanduser()
    ok = value.is_dir() if directory else value.is_file()
    print(f"{'OK' if ok else 'MISSING':7} {name}: {value}")
    return ok


def main() -> int:
    failures = 0
    checks = [
        ("APPWORLD_ROOT", os.environ.get("APPWORLD_ROOT", ""), True),
        (
            "APPWORLD_PYTHON",
            os.environ.get(
                "APPWORLD_PYTHON",
                "/usr/bin/python3",
            ),
            False,
        ),
        ("ALFWORLD_CONFIG", os.environ.get("ALFWORLD_CONFIG", ""), False),
        ("ALFWORLD_DATA", os.environ.get("ALFWORLD_DATA", ""), True),
        (
            "ALFWORLD_TRAIN_ROOT",
            os.environ.get("ALFWORLD_TRAIN_ROOT", ""),
            True,
        ),
        (
            "TOKENIZER_PATH",
            os.environ.get("TOKENIZER_PATH", ""),
            True,
        ),
        (
            "GMEMORY_ROOT",
            os.environ.get(
                "GMEMORY_ROOT",
                str(REPO_ROOT / "third_party" / "GMemory"),
            ),
            True,
        ),
    ]
    for name, value, directory in checks:
        if not value:
            print(f"MISSING {name}: environment variable is empty")
            failures += 1
        elif not check_path(name, value, directory=directory):
            failures += 1

    imports = [
        ("appworld_mas.protocol", "AppWorld MAS"),
        ("appworld_mas.gmemory_bridge", "G-Memory bridge"),
        ("sequential_mas.team", "ALFWorld team"),
        ("legomem_port.run", "ALFWorld runner"),
        ("gmemory_integration.memory", "G-Memory adapter"),
    ]
    for module, label in imports:
        try:
            __import__(module)
            print(f"OK      import {label}")
        except Exception as exc:
            print(f"FAIL    import {label}: {type(exc).__name__}: {exc}")
            failures += 1

    print(f"\n{'READY' if failures == 0 else 'NOT READY'}: {failures} issue(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
