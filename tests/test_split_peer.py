"""Exercise the split probe's placement checks on a CPU runner."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from tests import split_peer


def visible_devices(*uuids):
    torch = Mock()
    torch.cuda.device_count.return_value = len(uuids)
    torch.cuda.get_device_properties.side_effect = lambda i: SimpleNamespace(uuid=uuids[i])
    return patch.dict("sys.modules", torch=torch)


class SplitPlacement(TestCase):
    def test_aliases_fail_before_prompt_or_worker_setup(self):
        uuid = "01234567-89ab-cdef-0123-456789abcdef"
        with visible_devices(uuid, "GPU-" + uuid.upper()), patch.object(split_peer, "prompts") as prompts:
            with self.assertRaisesRegex(RuntimeError, "distinct GPUs"):
                split_peer.run(SimpleNamespace(model="fixture"))
            prompts.assert_not_called()

    def test_report_uses_visible_device_order(self):
        first = "abcdef01-2345-6789-abcd-ef0123456789"
        second = "01234567-89ab-cdef-0123-456789abcdef"
        with visible_devices(first, second):
            self.assertEqual(split_peer.device_ids("fixture"), {
                "prefill": "GPU-" + first, "peer": "GPU-" + first, "decode": "GPU-" + second,
            })
