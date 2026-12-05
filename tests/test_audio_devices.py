import unittest

from core.audio_devices import resolve_device


class AudioDeviceResolutionTests(unittest.TestCase):
    def setUp(self):
        self.hostapis = [
            {"name": "MME"},
            {"name": "Windows WASAPI"},
        ]
        self.devices = [
            {
                "name": "Laptop Speakers",
                "hostapi": 0,
                "max_input_channels": 0,
                "max_output_channels": 2,
            },
            {
                "name": "USB Headset",
                "hostapi": 1,
                "max_input_channels": 1,
                "max_output_channels": 2,
            },
        ]

    def test_resolves_saved_device_after_portaudio_index_changes(self):
        config = {
            "input_device": 14,
            "input_device_name": "USB Headset",
            "input_hostapi_name": "Windows WASAPI",
        }

        result = resolve_device(
            "input", config, self.devices, self.hostapis, (0, 0)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], 1)
        self.assertEqual(result[1]["name"], "USB Headset")

    def test_missing_named_device_does_not_silently_select_another_microphone(self):
        config = {
            "input_device": 0,
            "input_device_name": "USB Headset",
            "input_hostapi_name": "Windows WASAPI",
        }

        result = resolve_device(
            "input", config, self.devices[:1], self.hostapis, (0, 0)
        )

        self.assertIsNone(result)

    def test_out_of_range_legacy_device_id_is_reported_unavailable(self):
        config = {"input_device": 15}

        result = resolve_device(
            "input", config, self.devices, self.hostapis, (0, 0)
        )

        self.assertIsNone(result)

    def test_default_device_is_used_when_no_device_was_saved(self):
        result = resolve_device(
            "output", {}, self.devices, self.hostapis, (0, 0)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], 0)
        self.assertEqual(result[1]["name"], "Laptop Speakers")

    def test_saved_device_must_support_requested_direction(self):
        config = {"output_device_name": "USB Headset", "output_hostapi_name": "Windows WASAPI"}

        result = resolve_device(
            "output", config, self.devices, self.hostapis, (0, 0)
        )

        self.assertIsNotNone(result)
        self.assertEqual(result[0], 1)


if __name__ == "__main__":
    unittest.main()
