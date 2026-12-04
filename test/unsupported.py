"""`skip_unsupported`: a test of a feature the backend lacks is skipped, not an error.

compushady reports a missing feature as NotImplementedError (COMPUSHADY_ERROR_UNSUPPORTED). The
legacy bindless pipelines on MoltenVK report a ValueError saying "is not supported"; that one is
skipped too. Any other error still fails the test.
"""
import functools
import inspect
import unittest


def _wrap(test):
    @functools.wraps(test)
    def wrapper(self, *args, **kwargs):
        try:
            return test(self, *args, **kwargs)
        except NotImplementedError as e:
            raise unittest.SkipTest(str(e))
        except ValueError as e:
            if "is not supported" in str(e):
                raise unittest.SkipTest(str(e))
            raise

    return wrapper


def skip_unsupported(target):
    """Decorate a test method, or a TestCase class (every test_* method)."""
    if inspect.isclass(target):
        for name, member in list(vars(target).items()):
            if name.startswith("test") and callable(member):
                setattr(target, name, _wrap(member))
        return target
    return _wrap(target)
