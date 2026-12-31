import inspect
import unittest
from importlib.resources import files
from typing import get_type_hints

from zerorot import ZeroRotAdapter


class TestAdapterTyping(unittest.TestCase):
    def test_package_has_type_marker(self):
        self.assertTrue(files("zerorot").joinpath("py.typed").is_file())

    def test_public_methods_have_resolvable_annotations(self):
        methods = inspect.getmembers(ZeroRotAdapter, inspect.isfunction)
        for name, method in methods:
            if name.startswith("_") and name != "__init__":
                continue
            with self.subTest(method=name):
                hints = get_type_hints(method)
                self.assertIn("return", hints)
                for param in inspect.signature(method).parameters:
                    if param != "self":
                        self.assertIn(param, hints)
