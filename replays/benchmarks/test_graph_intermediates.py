from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .graph_intermediates import capture, observations_for


class TokenCapture(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(select="token_cases")
        self.case = dict(prompt_index=0, step=1, tokens=[3, 6, 9, 43], native_id=2, reference_id=3)

    def test_cases_need_no_tokenizer(self):
        report = dict(token_cases=[self.case])
        self.assertEqual(observations_for(self.args, report), [self.case])
        for invalid in (dict(tokens=[]), dict(tokens=[3, False]), dict(step=4),
                        dict(prompt_index=-1), dict(reference_id=True), dict(native_id=-1)):
            with self.assertRaises(ValueError):
                observations_for(self.args, dict(token_cases=[dict(self.case, **invalid)]))

    @patch("replays.benchmarks.graph_intermediates.instrument")
    @patch("replays.benchmarks.graph_intermediates.onnx_graph")
    @patch("replays.benchmarks.graph_intermediates.torch_graph")
    def test_align_only_identical_graph_and_weights(self, source, onnx, build):
        import json
        from unittest.mock import Mock
        self.args.reference = Mock()
        self.args.source, self.args.onnx = "src.pt2", "peer.onnx"
        identity = dict(graph_sha256="a"*64, weights_sha256="b"*64)
        self.args.reference.read_bytes.return_value = json.dumps(dict(**identity, token_cases=[self.case]))
        source.return_value.identity.return_value = identity
        for field in identity:
            onnx.return_value.identity.return_value = {**identity, field: "c"*64}
            with self.assertRaisesRegex(ValueError, "cannot align"):
                capture(self.args, None)
        build.assert_not_called()
