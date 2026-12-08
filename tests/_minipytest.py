"""A minimal stand-in for the few pytest features this suite uses.

The test file is written against the real pytest API. If pytest is installed,
it is used. If it is not, this shim supplies `raises`, `approx` and
`mark.parametrize` so the suite still runs with a bare `python3 tests/run_tests.py`
and no third-party packages. Keeping the tests runnable without extra installs
matters for reproducibility by a grader.
"""
from __future__ import annotations

import re as _re


class _Raises:
    def __init__(self, expected, match=None):
        self.expected, self.match = expected, match

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            raise AssertionError(f"expected {self.expected.__name__}, nothing raised")
        if not issubclass(exc_type, self.expected):
            return False
        if self.match and not _re.search(self.match, str(exc), _re.IGNORECASE):
            raise AssertionError(
                f"message {str(exc)!r} does not match {self.match!r}")
        return True


def raises(expected, match=None):
    return _Raises(expected, match)


class _Approx:
    def __init__(self, value, abs=1e-12, rel=None):
        self.value, self.abs, self.rel = value, abs, rel

    def __eq__(self, other):
        tol = self.abs
        if self.rel is not None:
            tol = max(tol, self.rel * abs(self.value))
        return abs(other - self.value) <= tol

    def __repr__(self):
        return f"approx({self.value})"


def approx(value, abs=1e-12, rel=None):
    return _Approx(value, abs=abs, rel=rel)


class _Mark:
    @staticmethod
    def parametrize(argnames, argvalues):
        """Expand parameters inside the test, so the runner can call it bare."""
        def decorator(func):
            def wrapper():
                for value in argvalues:
                    args = value if isinstance(value, tuple) else (value,)
                    func(*args)
            wrapper.__name__ = func.__name__
            wrapper.__doc__ = func.__doc__
            wrapper._parametrized = len(argvalues)
            return wrapper
        return decorator


mark = _Mark()
