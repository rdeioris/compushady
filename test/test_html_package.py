"""Which native library `import compushady` picks when compushady-html is installed."""
import os
import shutil
import sys
import tempfile
import types
import unittest
import warnings

from compushady import _native


class HtmlPackageTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.addCleanup(setattr, _native, "lib_dir", _native.lib_dir)
        self.addCleanup(self.package, sys.modules.get("compushady_html"))
        self.package(None)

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


if __name__ == "__main__":
    unittest.main()
