"""Check native launcher defaults and recorded overrides without GPU packages."""
import ctypes
import errno
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from hohlraum.experiments import calibrate_ssd, reproduce, run
from hohlraum.experiments.backends.hisim import case as hisim_case, validate as hisim_validate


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
    def launch_environment(self, overrides, *, flags=(), policy='unlimited', cold_cache=False,
                           reproduce_flags=None):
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
                native_server_args=str(profile), ssd_directory=str(root), priors=str(root))))
            protocol = run.read_serving_protocol()
            protocol['cold_cache_after_warmup'] = cold_cache
            protocol_path = root/'protocol.json'
            protocol_path.write_text(json.dumps(protocol))
            output = root/'output'
            argv = ['run', '--backend', 'sglang', '--assets', str(assets),
                    '--seed', '94266', '--policies', policy, '--output', str(output),
                    '--protocol', str(protocol_path), *flags]
            if cold_cache:
                argv += ['--warmup-checkpoint', str(rows)]

            def subprocess_run(command, **kwargs):
                if command[1:3] == ['-m', 'hohlraum.experiments.run']:
                    expected = '--no-dynamic-capacity' if '--no-dynamic-capacity' in reproduce_flags else '--dynamic-capacity'
                    self.assertIn(expected, command)
                    with patch.object(sys, 'argv', ['run', *command[3:]]):
                        run.main()
                return SimpleNamespace(returncode=0)

            with patch.dict(os.environ, overrides, clear=True), \
                    patch.object(sys, 'argv', argv), \
                    patch('hohlraum.experiments.preprocessing.validation.ensure_inputs',
                          return_value=(selection, {})), \
                    patch.object(run, 'gpu_inventory', return_value={}), \
                    patch.object(run, 'call'), \
                    patch.object(run, 'lifecycle_environment', return_value={}), \
                    patch.object(reproduce, 'ensure_resources'), \
                    patch.object(reproduce, 'prepare_python', return_value=sys.executable), \
                    patch.object(reproduce, 'resolve_model', return_value=root), \
                    patch.object(reproduce, 'prepare_assets', return_value={('playing', 94266, 37): assets}), \
                    patch.object(reproduce.shutil, 'which', return_value='/usr/bin/c++'), \
                    patch.object(reproduce.subprocess, 'run', side_effect=subprocess_run), \
                    patch('builtins.print'), \
                    patch.object(run.subprocess, 'Popen', side_effect=RuntimeError('stop before launch')) as launch:
                with self.assertRaisesRegex(RuntimeError, '^stop before launch$'):
                    if reproduce_flags is None:
                        run.main()
                    else:
                        suite = root/'suite'
                        suite_argv = ['reproduce', '--datasets', 'playing', '--seeds', '94266',
                                      '--loads', 'medium', '--policies', policy, '--ssd', str(root),
                                      '--output', str(suite), *reproduce_flags]
                        with patch.object(sys, 'argv', suite_argv):
                            reproduce.main()
                        self.fail('expected launch to be intercepted')
                env = launch.call_args.kwargs['env']
                case = Path(env['HOHLRAUM_CONFIG']).parent
                recorded = json.loads((case/'environment.json').read_text())
                expected_io = dict(EXPECTED_STORAGE_IO, **overrides)
                if (overrides.get('SGLANG_HICACHE_FILE_EXCLUSIVE_RW', '').strip().lower()
                        in {'1', 'true', 'yes', 'on'}
                        and 'SGLANG_HICACHE_FILE_PREEMPT_RW' not in overrides):
                    expected_io['SGLANG_HICACHE_FILE_PREEMPT_RW'] = '0'
                for name, value in EXPECTED_STORAGE_IO.items():
                    with self.subTest(name=name):
                        self.assertEqual(env[name], expected_io[name])
                        self.assertEqual(recorded[name], env[name])
                        self.assertEqual(os.environ.get(name), overrides.get(name))
                for name, value in overrides.items():
                    self.assertEqual(recorded[name], value)
                return {name: json.loads((case/name).read_text())
                        for name in ('hohlraum.json', 'formal-policy.json') if (case/name).exists()}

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

    def test_exclusive_gate_disables_only_implicit_preemption(self):
        for value in ('1', ' true ', 'YES', 'On', '0', 'false', ''):
            with self.subTest(value=value):
                self.launch_environment({'SGLANG_HICACHE_FILE_EXCLUSIVE_RW': value})
        for preempt in ('1', '0', ''):
            with self.subTest(preempt=preempt):
                self.launch_environment({'SGLANG_HICACHE_FILE_EXCLUSIVE_RW': '1',
                                         'SGLANG_HICACHE_FILE_PREEMPT_RW': preempt})

    def test_run_dynamic_default_and_opt_out_in_both_policy_files(self):
        for flags, enabled in (((), True), (('--dynamic-capacity',), True),
                               (('--no-dynamic-capacity',), False)):
            for cold_cache in (False, True):
                with self.subTest(flags=flags, cold_cache=cold_cache):
                    configs = self.launch_environment({}, policy='staging', flags=flags,
                                                      cold_cache=cold_cache)
                    cfg = configs['hohlraum.json' if cold_cache else 'formal-policy.json']
                    self.assertIs(cfg['dynamic_capacity'], enabled)
                    self.assertEqual(cfg['staging_GB'], 30)
                    if enabled:
                        self.assertEqual(cfg['capacity_control']['mode'], 'throughput')
                    else:
                        self.assertNotIn('capacity_control', cfg)

    def test_reproduce_propagates_dynamic_default_and_opt_out(self):
        for flags, enabled in (((), True), (('--dynamic-capacity',), True),
                               (('--no-dynamic-capacity',), False)):
            with self.subTest(flags=flags):
                configs = self.launch_environment({}, policy='staging', reproduce_flags=flags)
                self.assertIs(configs['formal-policy.json']['dynamic_capacity'], enabled)
                self.assertFalse(configs['hohlraum.json']['enabled'])

    def test_programmatic_policy_default_remains_fixed(self):
        cfg = run.policy_config('staging', run.read_serving_protocol(), '.', 'library.so', 30)
        self.assertIs(cfg['dynamic_capacity'], False)
        self.assertNotIn('capacity_control', cfg)

    def test_hisim_accepts_default_and_opt_out_without_negative_case_flag(self):
        for flags, enabled in (((), True), (('--no-dynamic-capacity',), False)):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                profile = {'sim_config': {'platform': {k: 1 for k in (
                    'disk_read_bandwidth_gb', 'disk_write_bandwidth_gb',
                    'memory_read_bandwidth_gb', 'memory_write_bandwidth_gb')},
                    'predictor': {'database_path': str(root)}},
                    'server_args': {'model_path': str(root)}}
                (root/'profile.json').write_text(json.dumps(profile))
                (root/'rows.json').write_text('[]')
                selection = {'rows': str(root/'rows.json')}
                (root/'assets.json').write_text(json.dumps({
                    'hisim_profile': str(root/'profile.json'), 'priors': str(root),
                    'datasets': {'playing': {'94266': selection}}}))

                def call(command):
                    if 'prepare' in command:
                        self.assertEqual('--dynamic-capacity' in command, enabled)
                        self.assertNotIn('--no-dynamic-capacity', command)
                        with patch.object(sys, 'argv', ['case', *command[3:]]):
                            hisim_case.main()

                argv = ['run', '--backend', 'hisim', '--assets', str(root/'assets.json'),
                        '--policies', 'staging', '--output', str(root/'output'), *flags]
                with patch.dict(os.environ, {}, clear=True), patch.object(sys, 'argv', argv), \
                        patch.object(run, 'call', side_effect=call), \
                        patch('hohlraum.experiments.preprocessing.validation.ensure_inputs',
                              return_value=(selection, {})), \
                        patch.object(hisim_case, 'lifecycle_environment', return_value={}), \
                        patch('builtins.print'):
                    run.main()
                cfg = json.loads((root/'output/staging/formal_policy.json').read_text())
                self.assertIs(cfg['dynamic_capacity'], enabled)

    def test_hisim_validator_can_use_dynamic_runner_default(self):
        # The validator must tolerate capacity changes after staging activation.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root/'output/run/staging'
            case.mkdir(parents=True)
            values = {
                'initial-cache-check': dict(cold_start=True, initial_ssd_bytes=0,
                                            ssd_index=str(case/'keys.txt')),
                'warm_boundary': dict(cache_preserved=True, completed=1, formal_budget_bytes_per_rank=640),
                'activation-checks': dict(native_full_admission=True, activated=True,
                    same_ssd_backend=True, stage_limit_tokens=1, restored_requests=1,
                    resident_hashes=1, resident_hashes_missing_sli=0, resident_hashes_missing_hts=0),
                'horizon': dict(observed_clock_s=18000, horizon_s=18000, progress=dict(budget_bytes=640, completed=2)),
                'result': dict(completed=1, throughput=1, manifest=dict(
                    formal_seconds=14400, warmup_seconds=3600, formal_budget_reset=True,
                    dynamic_capacity=True)),
            }
            for name, value in values.items():
                (case/(name+'.json')).write_text(json.dumps(value))
            with patch.object(hisim_validate.subprocess, 'run') as launch, patch('builtins.print'):
                hisim_validate.validate(root, root/'output', sys.executable, profile=root/'profile', env={})
            self.assertNotIn('--no-dynamic-capacity', launch.call_args.args[0])
            self.assertEqual(json.loads((root/'output/validation.json').read_text())['status'], 'passed')


if __name__ == '__main__':
    unittest.main()
