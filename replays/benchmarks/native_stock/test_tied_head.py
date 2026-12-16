from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from materialize_tied_head import materialize


class TiedHead(unittest.TestCase):
    def test_bitwise_copy_from_nonzero_offset(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, dest = root / "src", root / "result"
            src.mkdir()
            config = dict(tie_word_embeddings=True, vocab_size=2, hidden_size=2)
            (src / "config.json").write_text(json.dumps(config))
            header = dict(other=dict(dtype="I32", shape=[1], data_offsets=[0, 4]))
            header["model.embed_tokens.weight"] = dict(dtype="BF16", shape=[2, 2], data_offsets=[4, 12])
            raw = json.dumps(header).encode()
            data = bytes.fromhex("01020304 0080 807f c17f 0100")
            original = len(raw).to_bytes(8, "little") + raw + data
            (src / "model.safetensors").write_bytes(original)
            materialize(src, dest)
            result = (dest / "model.safetensors").read_bytes()
            offset = 8 + int.from_bytes(result[:8], "little")
            updated = json.loads(result[8:offset])
            self.assertEqual(updated.pop("lm_head.weight"),
                             dict(dtype="BF16", shape=[2, 2], data_offsets=[12, 20]))
            self.assertEqual(header, updated)
            self.assertEqual(result[offset:], data + data[4:])
            self.assertEqual((src / "model.safetensors").read_bytes(), original)
            self.assertEqual(json.loads((dest / "config.json").read_text()), config)
            with self.assertRaisesRegex(ValueError, "explicit head"):
                materialize(dest, root / "duplicate")
            with self.assertRaises(FileExistsError):
                materialize(src, dest)
            config["tie_word_embeddings"] = False
            (src / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, "expected tied"):
                materialize(src, root / "untied")
