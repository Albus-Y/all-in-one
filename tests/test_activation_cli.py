import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from allin1 import cli


class ActivationCLITest(unittest.TestCase):
  def test_cli_passes_30fps_options_to_analyze(self):
    captured = {}

    def fake_analyze(**kwargs):
      captured.update(kwargs)

    with tempfile.TemporaryDirectory() as temp_dir:
      argv = [
        'allin1',
        '--activ',
        '--activ-fps',
        '30',
        '--event-sigma-ms',
        '16.667',
        '--out-dir',
        str(Path(temp_dir)),
        'song.wav',
      ]
      with patch.object(cli, 'analyze', fake_analyze), patch.object(sys, 'argv', argv):
        cli.main()

    self.assertTrue(captured['include_activations'])
    self.assertEqual(captured['activation_fps'], 30)
    self.assertAlmostEqual(captured['event_sigma_ms'], 16.667)

  def test_cli_default_preserves_100fps_raw_behavior(self):
    captured = {}
    argv = ['allin1', '--activ', 'song.wav']

    with patch.object(cli, 'analyze', lambda **kwargs: captured.update(kwargs)):
      with patch.object(sys, 'argv', argv):
        cli.main()

    self.assertTrue(captured['include_activations'])
    self.assertEqual(captured['activation_fps'], 100)
    self.assertIsNone(captured['event_sigma_ms'])

  def test_cli_rejects_invalid_activation_options(self):
    invalid_arguments = [
      ['--activ', '--activ-fps', '0', 'song.wav'],
      ['--activ', '--activ-fps', '101', 'song.wav'],
      ['--activ-fps', '30', 'song.wav'],
      ['--event-sigma-ms', '16.667', 'song.wav'],
      ['--activ', '--event-sigma-ms', '0', 'song.wav'],
    ]

    for args in invalid_arguments:
      with self.subTest(args=args):
        argv = ['allin1', *args]
        with patch.object(cli, 'analyze', lambda **kwargs: None):
          with patch.object(sys, 'argv', argv):
            with self.assertRaises(SystemExit) as raised:
              cli.main()
        self.assertEqual(raised.exception.code, 2)


if __name__ == '__main__':
  unittest.main()
