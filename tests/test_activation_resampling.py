import unittest

import numpy as np

from allin1.postprocessing.activation_resampling import (
  gaussian_rasterize_events,
  normalize_label_probabilities,
  overlap_average_resample,
  resample_activations_task_aware,
)
from allin1.typings import Segment


def make_raw_activations(num_frames):
  return {
    'beat': np.zeros(num_frames, dtype=np.float32),
    'downbeat': np.zeros(num_frames, dtype=np.float32),
    'segment': np.zeros(num_frames, dtype=np.float32),
    'label': np.full((10, num_frames), 0.1, dtype=np.float32),
  }


class ActivationResamplingTest(unittest.TestCase):
  def test_output_length_100_to_30(self):
    activations, info = resample_activations_task_aware(
      raw_activations=make_raw_activations(1000),
      beats=[],
      downbeats=[],
      segments=[],
      source_fps=100,
      target_fps=30,
    )

    self.assertEqual(activations['time'].shape, (300,))
    self.assertEqual(activations['beat'].shape, (300,))
    self.assertEqual(activations['label'].shape, (10, 300))
    self.assertEqual(info['fps'], 30)
    self.assertEqual(info['source_fps'], 100)

  def test_time_axis_uses_target_fps_seconds(self):
    activations, _ = resample_activations_task_aware(
      raw_activations=make_raw_activations(101),
      beats=[],
      downbeats=[],
      segments=[],
      source_fps=100,
      target_fps=30,
    )

    expected = np.arange(31, dtype=np.float64) / 30.0
    self.assertTrue(np.allclose(activations['time'], expected, atol=1e-6))

  def test_beat_peak_location(self):
    activations, _ = resample_activations_task_aware(
      raw_activations=make_raw_activations(200),
      beats=[1.0],
      downbeats=[],
      segments=[],
      source_fps=100,
      target_fps=30,
    )

    self.assertEqual(int(activations['beat'].argmax()), 30)

  def test_events_do_not_disappear_at_non_integer_sampling_ratio(self):
    beats = np.array([0.333, 0.777, 1.111, 1.999])
    channel = gaussian_rasterize_events(
      event_times=beats,
      duration_seconds=3.0,
      target_fps=30,
    )

    for beat in beats:
      with self.subTest(beat=beat):
        nearest = int(round(beat * 30))
        left = max(0, nearest - 1)
        right = min(len(channel), nearest + 2)
        self.assertGreater(channel[left:right].max(), 0.5)

  def test_segment_uses_internal_final_boundaries_only(self):
    segments = [
      Segment(start=0.0, end=1.0, label='intro'),
      Segment(start=1.0, end=3.0, label='verse'),
      Segment(start=3.0, end=3.0, label='end'),
    ]
    activations, _ = resample_activations_task_aware(
      raw_activations=make_raw_activations(300),
      beats=[],
      downbeats=[],
      segments=segments,
      source_fps=100,
      target_fps=30,
    )

    self.assertEqual(int(activations['segment'].argmax()), 30)
    self.assertEqual(activations['segment'][0], 0.0)

  def test_label_probability_normalization(self):
    rng = np.random.default_rng(0)
    label = rng.random((10, 1000))
    label /= label.sum(axis=0, keepdims=True)

    output = overlap_average_resample(
      values=label,
      source_fps=100,
      target_fps=30,
      axis=1,
    )
    output = normalize_label_probabilities(output)

    self.assertTrue(np.allclose(output.sum(axis=0), 1.0, atol=1e-5))

  def test_constant_label_is_preserved(self):
    label = np.zeros((10, 1000), dtype=np.float32)
    label[8] = 1.0

    output = overlap_average_resample(
      values=label,
      source_fps=100,
      target_fps=30,
      axis=1,
    )

    self.assertTrue(np.allclose(output[8], 1.0))
    self.assertTrue(np.allclose(output[:8], 0.0))
    self.assertTrue(np.allclose(output[9], 0.0))

  def test_partial_last_target_frame(self):
    values = np.ones(101, dtype=np.float32)
    output = overlap_average_resample(
      values=values,
      source_fps=100,
      target_fps=30,
    )

    self.assertEqual(len(output), 31)
    self.assertTrue(np.allclose(output, 1.0))

  def test_zero_sum_label_frame_becomes_uniform(self):
    label = np.zeros((10, 2), dtype=np.float32)
    output = normalize_label_probabilities(label)

    self.assertTrue(np.allclose(output, 0.1))
    self.assertTrue(np.allclose(output.sum(axis=0), 1.0))

  def test_invalid_target_fps_is_rejected(self):
    for target_fps in [0, -1, 101, 30.5, True]:
      with self.subTest(target_fps=target_fps):
        with self.assertRaises(ValueError):
          resample_activations_task_aware(
            raw_activations=make_raw_activations(100),
            beats=[],
            downbeats=[],
            segments=[],
            source_fps=100,
            target_fps=target_fps,
          )


if __name__ == '__main__':
  unittest.main()
