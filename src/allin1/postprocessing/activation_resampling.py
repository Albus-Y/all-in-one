from __future__ import annotations

from numbers import Integral
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from ..config import HARMONIX_LABELS
from ..typings import Segment


FloatArray = NDArray[np.float32]


def _validate_fps(
  source_fps: int,
  target_fps: int,
) -> None:
  if isinstance(source_fps, bool) or not isinstance(source_fps, Integral):
    raise ValueError(f'source_fps must be an integer, got {source_fps}')
  if isinstance(target_fps, bool) or not isinstance(target_fps, Integral):
    raise ValueError(f'target_fps must be an integer, got {target_fps}')
  if source_fps <= 0:
    raise ValueError(f'source_fps must be positive, got {source_fps}')

  if target_fps <= 0:
    raise ValueError(f'target_fps must be positive, got {target_fps}')

  if target_fps > source_fps:
    raise ValueError(
      'This module currently supports downsampling only: '
      f'source_fps={source_fps}, target_fps={target_fps}'
    )


def _validate_raw_activations(
  raw_activations: Mapping[str, np.ndarray],
) -> int:
  required_keys = {'beat', 'downbeat', 'segment', 'label'}
  missing = required_keys.difference(raw_activations.keys())
  if missing:
    raise KeyError(f'Missing activation keys: {sorted(missing)}')

  beat = np.asarray(raw_activations['beat'])
  downbeat = np.asarray(raw_activations['downbeat'])
  segment = np.asarray(raw_activations['segment'])
  label = np.asarray(raw_activations['label'])

  if beat.ndim != 1:
    raise ValueError(f'beat must have shape [time], got {beat.shape}')
  if downbeat.ndim != 1:
    raise ValueError(f'downbeat must have shape [time], got {downbeat.shape}')
  if segment.ndim != 1:
    raise ValueError(f'segment must have shape [time], got {segment.shape}')
  if label.ndim != 2:
    raise ValueError(f'label must have shape [classes, time], got {label.shape}')

  num_frames = beat.shape[0]
  if num_frames == 0:
    raise ValueError('Raw activations must contain at least one time frame')
  if downbeat.shape[0] != num_frames:
    raise ValueError('beat and downbeat must have the same time length')
  if segment.shape[0] != num_frames:
    raise ValueError('beat and segment must have the same time length')
  if label.shape[1] != num_frames:
    raise ValueError('beat and label must have the same time length')
  if label.shape[0] != len(HARMONIX_LABELS):
    raise ValueError(
      f'Expected {len(HARMONIX_LABELS)} label classes, got {label.shape[0]}'
    )

  return num_frames


def _target_frame_count(
  duration_seconds: float,
  target_fps: int,
) -> int:
  if not np.isfinite(duration_seconds) or duration_seconds < 0:
    raise ValueError(
      f'duration_seconds must be finite and non-negative, got {duration_seconds}'
    )
  if isinstance(target_fps, bool) or not isinstance(target_fps, Integral):
    raise ValueError(f'target_fps must be an integer, got {target_fps}')
  if target_fps <= 0:
    raise ValueError(f'target_fps must be positive, got {target_fps}')

  # Do not create an extra frame at the exact end of the activation interval.
  return int(np.ceil(duration_seconds * target_fps))


def make_time_axis(
  duration_seconds: float,
  target_fps: int,
) -> FloatArray:
  num_frames = _target_frame_count(duration_seconds, target_fps)
  return (
    np.arange(num_frames, dtype=np.float64) / float(target_fps)
  ).astype(np.float32)


def gaussian_rasterize_events(
  event_times: Sequence[float],
  duration_seconds: float,
  target_fps: int,
  sigma_seconds: Optional[float] = None,
  truncate_sigma: float = 4.0,
) -> FloatArray:
  """Rasterize second-based events as Gaussian pulses on a fixed-FPS grid."""
  frame_times = make_time_axis(duration_seconds, target_fps).astype(np.float64)

  if sigma_seconds is None:
    sigma_seconds = 0.5 / float(target_fps)
  if not np.isfinite(sigma_seconds) or sigma_seconds <= 0:
    raise ValueError(f'sigma_seconds must be finite and positive, got {sigma_seconds}')
  if not np.isfinite(truncate_sigma) or truncate_sigma <= 0:
    raise ValueError(f'truncate_sigma must be finite and positive, got {truncate_sigma}')

  output = np.zeros(frame_times.shape[0], dtype=np.float64)
  if len(event_times) == 0 or output.size == 0:
    return output.astype(np.float32)

  radius_frames = max(
    1,
    int(np.ceil(truncate_sigma * sigma_seconds * target_fps)),
  )

  for event_time in event_times:
    event_time = float(event_time)
    if not np.isfinite(event_time) or event_time < 0.0:
      continue
    if event_time >= duration_seconds:
      continue

    center = int(np.rint(event_time * target_fps))
    left = max(0, center - radius_frames)
    right = min(output.shape[0], center + radius_frames + 1)
    local_times = frame_times[left:right]
    pulse = np.exp(-0.5 * ((local_times - event_time) / sigma_seconds) ** 2)
    output[left:right] = np.maximum(output[left:right], pulse)

  return output.astype(np.float32)


def overlap_average_resample(
  values: np.ndarray,
  source_fps: int,
  target_fps: int,
  axis: int = -1,
) -> FloatArray:
  """Downsample piecewise-constant values using exact interval overlap averages."""
  _validate_fps(source_fps, target_fps)

  values = np.asarray(values, dtype=np.float64)
  if values.ndim == 0:
    raise ValueError('values must contain a time axis')

  values = np.moveaxis(values, axis, -1)
  original_shape = values.shape
  source_frames = original_shape[-1]
  if source_frames == 0:
    raise ValueError('Cannot resample an empty time axis')

  flat = values.reshape(-1, source_frames)
  duration_seconds = source_frames / float(source_fps)
  target_frames = _target_frame_count(duration_seconds, target_fps)

  source_edges = np.arange(source_frames + 1, dtype=np.float64) / float(source_fps)
  target_edges = np.arange(target_frames + 1, dtype=np.float64) / float(target_fps)
  target_edges = np.minimum(target_edges, duration_seconds)

  output = np.empty((flat.shape[0], target_frames), dtype=np.float64)
  for channel_index, channel in enumerate(flat):
    cumulative_area = np.concatenate([
      np.zeros(1, dtype=np.float64),
      np.cumsum(channel) / float(source_fps),
    ])
    cumulative_at_target_edges = np.interp(
      target_edges,
      source_edges,
      cumulative_area,
    )
    interval_area = np.diff(cumulative_at_target_edges)
    interval_width = np.diff(target_edges)
    output[channel_index] = np.divide(
      interval_area,
      interval_width,
      out=np.zeros_like(interval_area),
      where=interval_width > 0,
    )

  output = output.reshape(*original_shape[:-1], target_frames)
  output = np.moveaxis(output, -1, axis)
  return output.astype(np.float32)


def extract_segment_boundary_times(
  segments: Sequence[Segment],
  duration_seconds: float,
) -> List[float]:
  """Return internal segment starts, excluding zero and the track endpoint."""
  boundaries = []
  for segment in segments:
    start = float(segment.start)
    if np.isfinite(start) and 0.0 < start < duration_seconds:
      boundaries.append(start)
  return sorted(set(boundaries))


def normalize_label_probabilities(
  label_probabilities: np.ndarray,
  eps: float = 1e-8,
) -> FloatArray:
  label_probabilities = np.asarray(label_probabilities, dtype=np.float64)
  if label_probabilities.ndim != 2 or label_probabilities.shape[0] == 0:
    raise ValueError(
      'label_probabilities must have shape [classes, time] with at least one class'
    )
  if eps <= 0:
    raise ValueError(f'eps must be positive, got {eps}')
  if not np.all(np.isfinite(label_probabilities)):
    raise ValueError('label_probabilities must contain only finite values')

  label_probabilities = np.clip(label_probabilities, 0.0, None)
  denominator = label_probabilities.sum(axis=0, keepdims=True)
  normalized = np.divide(
    label_probabilities,
    denominator,
    out=np.zeros_like(label_probabilities),
    where=denominator > eps,
  )

  invalid_frames = denominator.reshape(-1) <= eps
  if np.any(invalid_frames):
    normalized[:, invalid_frames] = 1.0 / label_probabilities.shape[0]

  return normalized.astype(np.float32)


def resample_activations_task_aware(
  raw_activations: Mapping[str, np.ndarray],
  beats: Sequence[float],
  downbeats: Sequence[float],
  segments: Sequence[Segment],
  source_fps: int = 100,
  target_fps: int = 30,
  sigma_seconds: Optional[float] = None,
) -> Tuple[Dict[str, FloatArray], Dict[str, object]]:
  """Convert raw activations to task-aware activations at a lower target FPS."""
  _validate_fps(source_fps, target_fps)
  source_frames = _validate_raw_activations(raw_activations)
  duration_seconds = source_frames / float(source_fps)

  if sigma_seconds is None:
    sigma_seconds = 0.5 / float(target_fps)
  if not np.isfinite(sigma_seconds) or sigma_seconds <= 0:
    raise ValueError(f'sigma_seconds must be finite and positive, got {sigma_seconds}')

  boundary_times = extract_segment_boundary_times(segments, duration_seconds)
  label_resampled = overlap_average_resample(
    values=raw_activations['label'],
    source_fps=source_fps,
    target_fps=target_fps,
    axis=1,
  )
  label_resampled = normalize_label_probabilities(label_resampled)

  activations = {
    'time': make_time_axis(duration_seconds, target_fps),
    'beat': gaussian_rasterize_events(
      beats,
      duration_seconds,
      target_fps,
      sigma_seconds,
    ),
    'downbeat': gaussian_rasterize_events(
      downbeats,
      duration_seconds,
      target_fps,
      sigma_seconds,
    ),
    'segment': gaussian_rasterize_events(
      boundary_times,
      duration_seconds,
      target_fps,
      sigma_seconds,
    ),
    'label': label_resampled,
  }

  target_frames = activations['beat'].shape[0]
  for key in ('time', 'downbeat', 'segment'):
    if activations[key].shape[0] != target_frames:
      raise RuntimeError(f'Inconsistent target length for {key}')
  if activations['label'].shape[1] != target_frames:
    raise RuntimeError('Inconsistent target length for label')

  metadata = {
    'fps': int(target_fps),
    'source_fps': int(source_fps),
    'num_frames': int(target_frames),
    'duration_seconds': float(duration_seconds),
    'time_unit': 'second',
    'frame_time_formula': 'time[j] = j / fps',
    'activation_kind': 'task_aware_postprocessed',
    'event_sigma_seconds': float(sigma_seconds),
    'methods': {
      'beat': 'final_dbn_events_gaussian_rasterization',
      'downbeat': 'final_dbn_events_gaussian_rasterization',
      'segment': 'final_boundaries_gaussian_rasterization',
      'label': 'overlap_weighted_average_then_normalize',
    },
    'label_names': list(HARMONIX_LABELS),
  }

  return activations, metadata
