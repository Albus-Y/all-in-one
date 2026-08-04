import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from allin1.helpers import run_inference
from allin1.typings import AllInOneOutput, Segment


class FakeModel:
  def __init__(self, num_frames=100):
    self.cfg = SimpleNamespace(fps=100)
    self.output = AllInOneOutput(
      logits_beat=torch.zeros((1, num_frames)),
      logits_downbeat=torch.zeros((1, num_frames)),
      logits_section=torch.zeros((1, num_frames)),
      logits_function=torch.zeros((1, 10, num_frames)),
      embeddings=torch.zeros((1, 4, num_frames, 24)),
    )

  def __call__(self, spec):
    return self.output


class ActivationInferenceTest(unittest.TestCase):
  def setUp(self):
    self.temp_dir = tempfile.TemporaryDirectory()
    self.base_dir = Path(self.temp_dir.name)
    self.spec_path = self.base_dir / 'song.spec.npy'
    np.save(self.spec_path, np.zeros((4, 81, 100), dtype=np.float32))

  def tearDown(self):
    self.temp_dir.cleanup()

  def run_with_postprocessing_stubs(self, activation_fps):
    metrical = {
      'beats': [0.5],
      'downbeats': [0.5],
      'beat_positions': [1],
    }
    segments = [Segment(start=0.0, end=1.0, label='intro')]

    with patch(
      'allin1.helpers.postprocess_metrical_structure',
      return_value=metrical,
    ):
      with patch(
        'allin1.helpers.postprocess_functional_structure',
        return_value=segments,
      ):
        with patch('allin1.helpers.estimate_tempo_from_beats', return_value=120):
          return run_inference(
            path=self.base_dir / 'song.wav',
            spec_path=self.spec_path,
            model=FakeModel(),
            device='cpu',
            include_activations=True,
            include_embeddings=False,
            activation_fps=activation_fps,
          )

  def test_run_inference_preserves_raw_100fps_activations(self):
    result = self.run_with_postprocessing_stubs(activation_fps=100)

    self.assertEqual(
      set(result.activations),
      {'beat', 'downbeat', 'segment', 'label'},
    )
    self.assertEqual(result.activations['beat'].shape, (100,))
    self.assertEqual(result.activation_info['activation_kind'], 'raw_model_activation')
    self.assertEqual(result.activation_info['fps'], 100)

  def test_run_inference_builds_task_aware_30fps_activations(self):
    result = self.run_with_postprocessing_stubs(activation_fps=30)

    self.assertEqual(
      set(result.activations),
      {'time', 'beat', 'downbeat', 'segment', 'label'},
    )
    self.assertEqual(result.activations['time'].shape, (30,))
    self.assertEqual(result.activations['label'].shape, (10, 30))
    self.assertEqual(int(result.activations['beat'].argmax()), 15)
    self.assertEqual(
      result.activation_info['activation_kind'],
      'task_aware_postprocessed',
    )
    self.assertEqual(result.activation_info['fps'], 30)


if __name__ == '__main__':
  unittest.main()
