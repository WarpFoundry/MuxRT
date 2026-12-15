"""Regression checks for invalid comparison inputs."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from check_matched_bf16 import audit, fixture, load


class MatchedTest(unittest.TestCase):
    def test_mismatched_conditions(self):
        root = Path(__file__).resolve().parents[2]/"evidence/agent-mix"
        for arm,folder,reference in (("external","bf16-gate","external"),
                                     ("native","bf16-output","graph-phase")):
            sample = json.loads(load(root/"matched-bf16",arm+"-a"))
            ref = json.loads(load(root/folder,reference))
            def validate(data):
                audit(data,arm=="external",ref,sample["gpu"],fixture("native"))
            validate(sample)
            for key in ("gpu","input_sha256","files","version"):
                with self.subTest(arm=arm,key=key),self.assertRaises(ValueError):
                    validate(dict(sample,**{key:None}))
            for filename in ("config.json","model-00001-of-00003.safetensors","tokenizer.json"):
                changed = deepcopy(sample)
                changed["files"][filename] = "0"*64
                with self.subTest(arm=arm,file=filename),self.assertRaises(ValueError):
                    validate(changed)
            if arm=="native":
                with self.assertRaises(ValueError):
                    validate(dict(sample,worker="unknown"))
                continue
            for key,value in (("dtype","torch.float16"),("kv_dtype","torch.float32"),
                              ("head_dtype","torch.float32"),("blocks",127),
                              ("speculative",True),("quantization","awq"),
                              ("prefix",True),("temperature",1),("sequences",3)):
                data = deepcopy(sample)
                data["runtime"][key] = value
                with self.subTest(key=key),self.assertRaises(ValueError):
                    validate(data)


if __name__=="__main__":
    unittest.main()
