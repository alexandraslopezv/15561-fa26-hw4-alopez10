"""Run the test suite with or without pytest installed.

    python tests/run_tests.py        # works with no third-party packages
    python -m pytest tests/ -v       # identical suite, if pytest is available
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_robustness  # noqa: E402


def main() -> int:
    tests = [(name, fn) for name, fn in vars(test_robustness).items()
             if name.startswith("test_") and callable(fn)]
    passed, failures = 0, []
    for name, fn in sorted(tests):
        cases = getattr(fn, "_parametrized", 1)
        try:
            fn()
            passed += 1
            suffix = f" ({cases} cases)" if cases > 1 else ""
            print(f"  PASS  {name}{suffix}")
        except Exception:
            failures.append((name, traceback.format_exc()))
            print(f"  FAIL  {name}")

    print(f"\n{passed} passed, {len(failures)} failed, "
          f"out of {len(tests)} test functions")
    for name, tb in failures:
        print(f"\n--- {name} ---\n{tb}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
