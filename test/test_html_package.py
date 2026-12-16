"""Which native library `import compushady` picks when compushady-html is installed."""
import os
import shutil
import sys
import tempfile
import types
import unittest
import warnings
from unittest import mock

from compushady import _native


class HtmlPackageTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, _native, "lib_dir", _native.lib_dir)
        self.addCleanup(self.package, sys.modules.get("compushady_html"))
        self.package(None)
        patcher = mock.patch.dict(os.environ)  # COMPUSHADY_NATIVE_LIB is set when running the suite
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("COMPUSHADY_NATIVE_LIB", None)

    def package(self, module):
        if module is None:
            sys.modules.pop("compushady_html", None)
        else:
            sys.modules["compushady_html"] = module

    def lib(self, name, version):
        path = os.path.join(self.dir, name)
        os.mkdir(path)
        if version is not None:
            with open(os.path.join(path, "VERSION"), "w") as f:
                f.write(version + "\n")
        return path

    def install(self, version):
        module = types.ModuleType("compushady_html")
        module.lib_dir = self.lib("html", version)
        self.package(module)
        return module.lib_dir

    def test_the_same_version_is_used(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        html = self.install("1.0.0a4")
        open(os.path.join(html, "x.so"), "w").close()
        self.assertEqual(_native._html_library("x.so"), os.path.join(html, "x.so"))

    def test_another_version_is_refused_with_a_warning(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.install("1.0.0a3")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(_native._html_library("x.so"))
        self.assertEqual(len(caught), 1)
        self.assertIn("1.0.0a3", str(caught[0].message))

    def test_a_source_checkout_ignores_the_package(self):
        _native.lib_dir = self.lib("base", None)
        self.install("1.0.0a4")
        self.assertIsNone(_native._html_library("x.so"))

    def test_not_installed(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        sys.modules["compushady_html"] = None  # makes the import fail, installed or not
        self.assertIsNone(_native._html_library("x.so"))

    def warned(self):
        """_html_library("x.so") with its warnings: (result, [messages])."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = _native._html_library("x.so")
        return result, caught

    def test_a_package_without_lib_dir(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.package(types.ModuleType("compushady_html"))  # what a folder without __init__.py gives
        result, caught = self.warned()
        self.assertIsNone(result)
        self.assertEqual([c.category for c in caught], [RuntimeWarning])
        self.assertIn("lib_dir", str(caught[0].message))

    def test_a_package_without_version(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.install(None)
        result, caught = self.warned()
        self.assertIsNone(result)
        self.assertEqual([c.category for c in caught], [RuntimeWarning])
        self.assertIn("VERSION", str(caught[0].message))
        self.assertNotIn("None", str(caught[0].message))

    def test_a_package_without_its_library(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.install("1.0.0a4")
        result, caught = self.warned()
        self.assertIsNone(result)
        self.assertEqual([c.category for c in caught], [RuntimeWarning])
        self.assertIn("x.so", str(caught[0].message))

    def test_a_package_that_raises(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        sys.modules.pop("compushady_html", None)
        sys.path.insert(0, self.dir)
        self.addCleanup(sys.path.remove, self.dir)
        os.mkdir(os.path.join(self.dir, "compushady_html"))
        with open(os.path.join(self.dir, "compushady_html", "__init__.py"), "w") as f:
            f.write("raise RuntimeError('broken')\n")
        result, caught = self.warned()
        self.assertIsNone(result)
        self.assertEqual([c.category for c in caught], [RuntimeWarning])
        self.assertIn("broken", str(caught[0].message))

    def test_the_library_variable_wins_without_a_look_at_the_package(self):
        _native.lib_dir = self.lib("base", "1.0.0a4")
        self.install("1.0.0a3")
        os.environ["COMPUSHADY_NATIVE_LIB"] = "somewhere"
        result, caught = self.warned()
        self.assertIsNone(result)
        self.assertEqual(caught, [])

    def test_an_html_library_that_does_not_load_falls_back_to_the_base_one(self):
        name = _native._library_name()
        _native.lib_dir = self.lib("base", "1.0.0a4")
        html = self.install("1.0.0a4")
        for directory in (_native.lib_dir, html):
            open(os.path.join(directory, name), "w").close()
        loaded = []

        def cdll(path):
            loaded.append(path)
            if os.path.dirname(path) == html:
                raise OSError("cannot load")
            return "base library"

        with mock.patch.object(_native.ctypes, "CDLL", cdll):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                self.assertEqual(_native._load(), "base library")
        self.assertEqual(len(loaded), 2)
        self.assertEqual([c.category for c in caught], [RuntimeWarning])


if __name__ == "__main__":
    unittest.main()
