import argparse
import contextlib
import io
import logging
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# The dispatch and config paths do not use these optional runtime packages.
for _name, _attrs in (
    ('tensorboardX', {'SummaryWriter': object}),
    ('seaborn', {'set': lambda *a, **k: None,
                 'set_style': lambda *a, **k: None}),
):
    if _name not in sys.modules:
        _module = types.ModuleType(_name)
        for _key, _value in _attrs.items():
            setattr(_module, _key, _value)
        sys.modules[_name] = _module

import main
from runners import AnnealRunner, BaselineRunner, ScoreNetRunner, ToyRunner


CONFIG = {
    'training': {'batch_size': 8, 'n_epochs': 2},
    'data': {'dataset': 'MNIST', 'image_size': 28},
    'model': {'sigma_begin': 1.0, 'sigma_end': 0.01, 'num_classes': 3},
    'optim': {'optimizer': 'Adam', 'lr': 0.001, 'beta1': 0.9},
}
RUNNER_CLASSES = {
    'AnnealRunner': AnnealRunner,
    'BaselineRunner': BaselineRunner,
    'ScoreNetRunner': ScoreNetRunner,
    'ToyRunner': ToyRunner,
}


class ParseArgsAndConfigTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.old_cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.old_cwd)
        os.makedirs('configs')
        with open(os.path.join('configs', 'tiny.yml'), 'w') as f:
            yaml.safe_dump(CONFIG, f, default_flow_style=False)

    def _parse(self, extra_args):
        argv = ['main.py'] + extra_args
        handlers_before = list(logging.root.handlers)
        try:
            with mock.patch.object(sys, 'argv', argv):
                return main.parse_args_and_config()
        finally:
            for handler in list(logging.root.handlers):
                if handler not in handlers_before:
                    logging.root.removeHandler(handler)
                    handler.close()

    def test_train_config_is_loaded_and_saved_as_plain_yaml(self):
        args, config = self._parse(
            ['--config', 'tiny.yml', '--run', 'run', '--doc', 'unit'])
        self.assertEqual(config.training.batch_size, 8)
        self.assertEqual(config.model.sigma_end, 0.01)
        self.assertEqual(config.optim.lr, 0.001)
        expected_device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.assertEqual(config.device, expected_device)
        saved_path = os.path.join(args.run, 'logs', args.doc, 'config.yml')
        self.assertTrue(os.path.isfile(saved_path))
        with open(saved_path, 'r') as f:
            raw = f.read()
        self.assertNotIn('!!python', raw)
        self.assertEqual(yaml.safe_load(raw), CONFIG)

    def test_test_mode_loads_saved_config(self):
        self._parse(['--config', 'tiny.yml', '--run', 'run', '--doc', 'unit'])
        args, config = self._parse(
            ['--test', '--run', 'run', '--doc', 'unit'])
        self.assertEqual(config.training.batch_size, 8)
        self.assertEqual(config.optim.lr, 0.001)
        expected_device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.assertEqual(config.device, expected_device)

    def test_test_mode_loads_legacy_namespace_config(self):
        legacy = argparse.Namespace(**{
            key: argparse.Namespace(**value) for key, value in CONFIG.items()
        })
        log_dir = os.path.join('run', 'logs', 'legacy')
        os.makedirs(log_dir)
        with open(os.path.join(log_dir, 'config.yml'), 'w') as f:
            yaml.dump(legacy, f, default_flow_style=False)
        args, config = self._parse(
            ['--test', '--run', 'run', '--doc', 'legacy'])
        self.assertEqual(config.training.batch_size, 8)
        self.assertEqual(config.optim.lr, 0.001)
        expected_device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        self.assertEqual(config.device, expected_device)


class RunnerDispatchTest(unittest.TestCase):
    def _run_main(self, runner_name, test_mode):
        args = argparse.Namespace(
            runner=runner_name, test=test_mode, log='unused', comment='unit')
        config = argparse.Namespace()
        cls = RUNNER_CLASSES[runner_name]
        train_instances = []
        test_instances = []

        def fake_train(self):
            train_instances.append(self)

        def fake_test(self):
            test_instances.append(self)

        with mock.patch.object(
                main, 'parse_args_and_config', return_value=(args, config)):
            with mock.patch.object(cls, 'train', new=fake_train):
                with mock.patch.object(
                        cls, 'test', new=fake_test, create=True):
                    with contextlib.redirect_stdout(io.StringIO()):
                        result = main.main()
        return result, config, cls, train_instances, test_instances

    def test_registry_contains_four_real_runner_classes(self):
        self.assertEqual(main.RUNNERS, RUNNER_CLASSES)

    def test_training_dispatches_to_every_documented_runner(self):
        for runner_name in RUNNER_CLASSES:
            with self.subTest(runner=runner_name):
                result, config, cls, train_instances, test_instances = (
                    self._run_main(runner_name, False))
                self.assertEqual(result, 0)
                self.assertEqual(len(train_instances), 1)
                self.assertEqual(test_instances, [])
                instance = train_instances[0]
                self.assertIsInstance(instance, cls)
                self.assertIs(instance.config, config)

    def test_testing_dispatches_to_every_documented_runner(self):
        for runner_name in RUNNER_CLASSES:
            with self.subTest(runner=runner_name):
                result, config, cls, train_instances, test_instances = (
                    self._run_main(runner_name, True))
                self.assertEqual(result, 0)
                self.assertEqual(len(test_instances), 1)
                self.assertEqual(train_instances, [])
                instance = test_instances[0]
                self.assertIsInstance(instance, cls)
                self.assertIs(instance.config, config)

    def test_unlisted_runner_is_rejected_without_eval(self):
        for runner_name in ('NotARunner', "(lambda: 'AnnealRunner')()"):
            with self.subTest(runner=runner_name):
                args = argparse.Namespace(
                    runner=runner_name, test=False, log='unused', comment='unit')
                with mock.patch.object(
                        main, 'parse_args_and_config',
                        return_value=(args, argparse.Namespace())):
                    with contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises((KeyError, ValueError)):
                            main.main()


if __name__ == '__main__':
    unittest.main()
