import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from allin1.analyze import result_is_complete
from allin1.helpers import save_results
from allin1.typings import AnalysisResult
from allin1.utils import load_result


def make_result(path, fps=30, include_activations=True):
  num_frames = fps * 2
  activations = None
  activation_info = None

  if include_activations:
    activations = {
      'beat': np.zeros(num_frames, dtype=np.float32),
      'downbeat': np.zeros(num_frames, dtype=np.float32),
      'segment': np.zeros(num_frames, dtype=np.float32),
      'label': np.full((10, num_frames), 0.1, dtype=np.float32),
    }
    activation_info = {
      'fps': fps,
      'source_fps': 100,
      'num_frames': num_frames,
      'duration_seconds': 2.0,
      'activation_kind': (
        'raw_model_activation' if fps == 100 else 'task_aware_postprocessed'
      ),
      'event_sigma_seconds': 0.5 / fps,
    }
    if fps != 100:
      activations['time'] = np.arange(num_frames, dtype=np.float32) / fps

  return AnalysisResult(
    path=path,
    bpm=120,
    beats=[],
    downbeats=[],
    beat_positions=[],
    segments=[],
    activations=activations,
    activation_info=activation_info,
  )


class ActivationIOTest(unittest.TestCase):
  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
    self.out_dir = Path(self.temp_dir.name)

  def tearDown(self):
    self.temp_dir.cleanup()

  def test_save_and_load_30fps_activation(self):
    result = make_result(self.out_dir / 'song.wav', fps=30)
    save_results(result, self.out_dir)

    json_path = self.out_dir / 'song.json'
    activation_path = self.out_dir / 'song.activ.30fps.npz'
    self.assertTrue(json_path.is_file())
    self.assertTrue(activation_path.is_file())

    data = json.loads(json_path.read_text())
    self.assertEqual(data['activation_info']['file'], activation_path.name)
    self.assertEqual(data['activation_info']['fps'], 30)
    self.assertEqual(result.activation_info['file'], activation_path.name)

    loaded = load_result(json_path)
    self.assertEqual(loaded.activation_info['fps'], 30)
    self.assertEqual(
      set(loaded.activations),
      {'time', 'beat', 'downbeat', 'segment', 'label'},
    )
    self.assertEqual(loaded.activations['label'].shape, (10, 60))

  def test_100fps_activation_keeps_legacy_filename_and_keys(self):
    result = make_result(self.out_dir / 'song.wav', fps=100)
    save_results(result, self.out_dir)

    activation_path = self.out_dir / 'song.activ.npz'
    self.assertTrue(activation_path.is_file())
    with np.load(activation_path) as activations:
      self.assertEqual(
        set(activations.files),
        {'beat', 'downbeat', 'segment', 'label'},
      )

    data = json.loads((self.out_dir / 'song.json').read_text())
    self.assertEqual(data['activation_info']['file'], 'song.activ.npz')
    self.assertEqual(
      data['activation_info']['activation_kind'],
      'raw_model_activation',
    )

  def test_load_result_supports_legacy_json_without_metadata(self):
    json_path = self.out_dir / 'song.json'
    json_path.write_text(json.dumps({
      'path': str(self.out_dir / 'song.wav'),
      'bpm': 120,
      'beats': [],
      'downbeats': [],
      'beat_positions': [],
      'segments': [],
    }))
    np.savez(
      self.out_dir / 'song.activ.npz',
      beat=np.zeros(10),
      downbeat=np.zeros(10),
      segment=np.zeros(10),
      label=np.full((10, 10), 0.1),
    )

    loaded = load_result(json_path)
    self.assertIsNone(loaded.activation_info)
    self.assertEqual(
      set(loaded.activations),
      {'beat', 'downbeat', 'segment', 'label'},
    )

  def test_json_omits_activation_info_when_activations_not_requested(self):
    result = make_result(
      self.out_dir / 'song.wav',
      include_activations=False,
    )
    save_results(result, self.out_dir)

    data = json.loads((self.out_dir / 'song.json').read_text())
    self.assertNotIn('activation_info', data)
    self.assertFalse((self.out_dir / 'song.activ.npz').exists())

  def test_cache_requires_matching_fps_file_and_metadata(self):
    result = make_result(self.out_dir / 'song.wav', fps=30)
    save_results(result, self.out_dir)
    json_path = self.out_dir / 'song.json'

    self.assertTrue(result_is_complete(
      json_path,
      include_activations=True,
      include_embeddings=False,
      activation_fps=30,
    ))

    # Another FPS artifact is insufficient when JSON still points to 30 FPS.
    np.savez(self.out_dir / 'song.activ.npz', beat=np.zeros(1))
    self.assertFalse(result_is_complete(
      json_path,
      include_activations=True,
      include_embeddings=False,
      activation_fps=100,
    ))

  def test_cache_requires_matching_event_sigma(self):
    result = make_result(self.out_dir / 'song.wav', fps=30)
    save_results(result, self.out_dir)

    self.assertFalse(result_is_complete(
      self.out_dir / 'song.json',
      include_activations=True,
      include_embeddings=False,
      activation_fps=30,
      event_sigma_seconds=0.025,
    ))


if __name__ == '__main__':
  unittest.main()
