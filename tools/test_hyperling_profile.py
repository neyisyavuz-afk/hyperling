"""tools/test_hyperling_profile.py - HyperLing's engine profile: maya.py --engine-profile laid over a setup's args."""
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import maya  # noqa: E402


class EngineProfile(unittest.TestCase):
    def test_the_shipped_profile_reads_and_has_no_paths(self):
        p, args, env = maya.engine_profile("configs/ling-3.2-air-24gb-64gb.json")
        self.assertTrue(p.is_file())
        self.assertIn("--host-sparse", args)
        self.assertEqual(env, {"LING_MLA_DEC": "2", "LING_MLA_PF": "3", "LING_MLA_COMBINE": "2",
                               "LING_MLA_DEC_UNPACK": "2", "LING_MLA_DEC_SPLITS": "full",
                               "MAYA_LING_AS_WRITTEN": "1"})
        self.assertFalse([a for a in args if "/" in a or "\\" in a])
        self.assertEqual(json.loads(p.read_text())["model"], "ling-3.2-air-maya-l")

    def test_flags_replace_add_and_keep_hand_set_ones(self):
        args = ["--serve", "--gguf", "m.gguf", "--max-context", "65536", "--kv", "fp16", "--drafting", "auto",
                "--ram-cap-gib", "30", "--onepass-cuts"]
        laid = maya.lay_profile_args(args, ["--max-context", "262144", "--kv", "q8", "--host-sparse", "--onepass-cuts",
                                            "--ram-cap-gib", "40", "--warm-blend", "0.5"], skip={"--ram-cap-gib"})
        self.assertEqual(args, ["--serve", "--gguf", "m.gguf", "--max-context", "262144", "--kv", "q8", "--drafting",
                                "auto", "--ram-cap-gib", "30", "--onepass-cuts", "--host-sparse", "--warm-blend",
                                "0.5"])
        self.assertNotIn("--ram-cap-gib 40", laid)
        self.assertEqual(args.count("--onepass-cuts"), 1)

    def test_build_jobs(self):
        import os
        from unittest import mock
        with mock.patch.dict(os.environ, {"MAYA_BUILD_JOBS": "2"}):
            self.assertEqual(maya.build_jobs(12), 2)
        with mock.patch.dict(os.environ, {"MAYA_BUILD_JOBS": "x"}):
            self.assertEqual(maya.build_jobs(12), 12)


if __name__ == "__main__":
    unittest.main()
