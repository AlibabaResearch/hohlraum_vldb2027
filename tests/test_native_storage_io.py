"""Check native launcher defaults and recorded overrides without GPU packages."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hohlraum.experiments import run


EXPECTED_STORAGE_IO = {
    'SGLANG_HICACHE_FILE_EXACT_INDEX': '1',
    'SGLANG_HICACHE_FILE_DIRECT_IO': '1',
    'SGLANG_HICACHE_FILE_PREEMPT_RW': '1',
    'SGLANG_HICACHE_FILE_PREEMPT_CHUNK_MB': '4.0',
    'SGLANG_HICACHE_FILE_PREEMPT_HIGH_WATER': '0.75',
    'SGLANG_HICACHE_FILE_PREEMPT_LOW_WATER': '0.50',
    'SGLANG_HICACHE_FILE_WRITE_BOUNCE_GB': '8.0',
    'SGLANG_HICACHE_FILE_EXCLUSIVE_RW': '0',
    'SGLANG_HICACHE_FILE_WRITE_FSYNC': '0',
    'SGLANG_HICACHE_FILE_IO_WORKERS': '8',
    'SGLANG_HICACHE_FILE_WRITE_WORKERS': '1',
    'SGLANG_HICACHE_FILE_READ_PRIORITY': '0',
}


class NativeStorageIOTests(unittest.TestCase):
    def launch_environment(self, overrides):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = root/'rows.json'
            rows.write_text('[]')
            profile = root/'server_args.json'
            profile.write_text(json.dumps(dict(hicache_storage_backend='file', model_path=str(root))))
            selection = dict(rows=str(rows))
            assets = root/'assets.json'
            assets.write_text(json.dumps(dict(
                datasets={'playing': {'94266': selection}},
                native_server_args=str(profile), ssd_directory=str(root))))
            output = root/'output'
            argv = ['run', '--backend', 'sglang', '--assets', str(assets),
                    '--seed', '94266', '--policies', 'unlimited', '--output', str(output)]
            with patch.dict(os.environ, overrides, clear=True), \
                    patch.object(sys, 'argv', argv), \
                    patch('hohlraum.experiments.preprocessing.validation.ensure_inputs',
                          return_value=(selection, {})), \
                    patch.object(run, 'gpu_inventory', return_value={}), \
                    patch.object(run.subprocess, 'Popen', side_effect=RuntimeError('stop before launch')) as launch:
                with self.assertRaisesRegex(RuntimeError, '^stop before launch$'):
                    run.main()
                env = launch.call_args.kwargs['env']
                recorded = json.loads((output/'unlimited/environment.json').read_text())
                for name, value in EXPECTED_STORAGE_IO.items():
                    with self.subTest(name=name):
                        self.assertEqual(env[name], overrides.get(name, value))
                        self.assertEqual(recorded[name], env[name])
                        self.assertEqual(os.environ.get(name), overrides.get(name))
                for name, value in overrides.items():
                    self.assertEqual(recorded[name], value)

    def test_paper_defaults_reach_subprocess_and_environment_json(self):
        self.launch_environment({})

    def test_explicit_overrides_and_other_hicache_settings_are_preserved(self):
        self.launch_environment({
            'SGLANG_HICACHE_FILE_EXACT_INDEX': '0',
            'SGLANG_HICACHE_FILE_DIRECT_IO': '0',
            'SGLANG_HICACHE_FILE_PREEMPT_RW': '0',
            'SGLANG_HICACHE_FILE_PREEMPT_CHUNK_MB': '2.0',
            'SGLANG_HICACHE_FILE_PREEMPT_HIGH_WATER': '0.90',
            'SGLANG_HICACHE_FILE_PREEMPT_LOW_WATER': '0.40',
            'SGLANG_HICACHE_FILE_WRITE_BOUNCE_GB': '0.0',
            'SGLANG_HICACHE_FILE_EXCLUSIVE_RW': '1',
            'SGLANG_HICACHE_FILE_WRITE_FSYNC': '1',
            'SGLANG_HICACHE_FILE_IO_WORKERS': '4',
            'SGLANG_HICACHE_FILE_WRITE_WORKERS': '2',
            'SGLANG_HICACHE_FILE_READ_PRIORITY': '1',
            'SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE': '400G',
            'SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO': '0.99',
            'SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE': '80G',
        })

    def test_empty_env_value_is_preserved(self):
        self.launch_environment({'SGLANG_HICACHE_FILE_DIRECT_IO': ''})


if __name__ == '__main__':
    unittest.main()
