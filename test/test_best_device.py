import os
import unittest
from unittest import mock

import compushady

GIB = 1 << 30


class FakeDevice:
    def __init__(self, name, memory, features=(), is_hardware=True, is_discrete=True):
        self.name = name
        self.dedicated_video_memory = memory
        self.is_hardware = is_hardware
        self.is_discrete = is_discrete
        self.features = features
        self.asked = False

    def has_feature(self, name):
        self.asked = True
        return name in self.features


class BestDeviceTests(unittest.TestCase):
    def setUp(self):
        # An 8 GB pair as the drivers report them: the GTX counts its 246 MiB CPU window twice.
        self.radeon = FakeDevice("RX 6650 XT", 8589934592, ("raytracing",))
        self.geforce = FakeDevice("GTX 1070 Ti", 8847884288)
        self.software = FakeDevice("llvmpipe", 0, ("raytracing", "mesh_shader"), is_hardware=False, is_discrete=False)

    def test_memory_in_whole_gib(self):
        self.assertIs(compushady._best_of([self.radeon, self.geforce, self.software]), self.radeon)
        # A tie is the first listed.
        self.assertIs(compushady._best_of([self.geforce, self.radeon]), self.geforce)
        bigger = FakeDevice("12 GB", 12 * GIB)
        self.assertIs(compushady._best_of([self.radeon, bigger]), bigger)

    def test_features(self):
        bigger = FakeDevice("12 GB, no ray tracing", 12 * GIB)
        self.assertIs(compushady._best_of([bigger, self.geforce, self.radeon], ["raytracing"]), self.radeon)
        # Software only when no hardware device has them.
        self.assertIs(compushady._best_of([self.software, self.radeon], ["raytracing"]), self.radeon)
        self.assertIs(compushady._best_of([self.radeon, self.software], ["raytracing", "mesh_shader"]), self.software)
        with self.assertRaisesRegex(NotImplementedError, "density_map"):
            compushady._best_of([self.radeon, self.software], ["density_map"])

    def test_lesser_devices_are_not_opened(self):
        compushady._best_of([self.geforce, self.radeon, self.software], ["raytracing"])
        self.assertTrue(self.geforce.asked)
        self.assertFalse(self.software.asked)

    def test_a_single_name_is_refused(self):
        self.assertRaises(TypeError, compushady._best_of, [self.radeon], "raytracing")

    def test_environment(self):
        with mock.patch.dict(os.environ, COMPUSHADY_DEVICE="1"), mock.patch.object(
            compushady, "get_discovered_devices", lambda: [self.radeon, self.geforce]
        ):
            self.assertIs(compushady.get_best_device(), self.geforce)
            with self.assertRaisesRegex(NotImplementedError, "GTX 1070 Ti.*raytracing"):
                compushady.get_best_device(features=["raytracing"])


class FeatureTests(unittest.TestCase):
    def test_names(self):
        device = compushady.get_current_device()
        self.assertTrue(device.has_feature("compute"))
        # The names are those of the has_* properties.
        names = [n[4:] for n in dir(type(device)) if n.startswith("has_") and n != "has_feature"]
        self.assertGreater(len(names), 20)
        for name in names:
            self.assertEqual(device.has_feature(name), getattr(device, "has_" + name), name)
        for name in ("raytracing", "raytracing_pipeline", "mesh_shader"):
            self.assertIsInstance(device.has_feature(name), bool)
        self.assertEqual(device.has_feature("mesh_shader"), device.mesh_shader_limits is not None)
        with self.assertRaisesRegex(ValueError, "opacity_micromap"):
            device.has_feature("opacity_micromaps")

    def test_get_best_device(self):
        self.assertTrue(compushady.get_best_device(features=["compute"]).has_feature("compute"))
        self.assertRaises(ValueError, compushady.get_best_device, features=["warp_drive"])


if __name__ == "__main__":
    unittest.main()
