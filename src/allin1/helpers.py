import numpy as np
import json
import torch

from dataclasses import asdict
from pathlib import Path
from glob import glob
from typing import List, Mapping, Optional, Union
from .utils import mkpath, compact_json_number_array
from .typings import AllInOneOutput, AnalysisResult, PathLike
from .config import HARMONIX_LABELS
from .postprocessing import (
  postprocess_metrical_structure,
  postprocess_functional_structure,
  estimate_tempo_from_beats,
  resample_activations_task_aware,
)


def run_inference(
  path: Path,
  spec_path: Path,
  model: torch.nn.Module,
  device: str,
  include_activations: bool,
  include_embeddings: bool,
  activation_fps: int = 100,
  event_sigma_seconds: Optional[float] = None,
) -> AnalysisResult:
  spec = np.load(spec_path)
  spec = torch.from_numpy(spec).unsqueeze(0).to(device)

  logits = model(spec)

  metrical_structure = postprocess_metrical_structure(logits, model.cfg)
  functional_structure = postprocess_functional_structure(logits, model.cfg)
  bpm = estimate_tempo_from_beats(metrical_structure['beats'])

  result = AnalysisResult(
    path=path,
    bpm=bpm,
    segments=functional_structure,
    **metrical_structure,
  )

  if include_activations:
    raw_activations = compute_activations(logits)

    if activation_fps == model.cfg.fps:
      result.activations = raw_activations
      source_frames = raw_activations['beat'].shape[0]
      duration_seconds = source_frames / float(model.cfg.fps)
      result.activation_info = {
        'fps': int(model.cfg.fps),
        'source_fps': int(model.cfg.fps),
        'num_frames': int(source_frames),
        'duration_seconds': float(duration_seconds),
        'time_unit': 'second',
        'frame_time_formula': 'time[j] = j / fps',
        'activation_kind': 'raw_model_activation',
        'methods': {
          'beat': 'sigmoid',
          'downbeat': 'sigmoid',
          'segment': 'sigmoid',
          'label': 'softmax',
        },
        'label_names': list(HARMONIX_LABELS),
      }
    else:
      result.activations, result.activation_info = resample_activations_task_aware(
        raw_activations=raw_activations,
        beats=result.beats,
        downbeats=result.downbeats,
        segments=result.segments,
        source_fps=model.cfg.fps,
        target_fps=activation_fps,
        sigma_seconds=event_sigma_seconds,
      )

  if include_embeddings:
    result.embeddings = logits.embeddings[0].cpu().numpy()

  return result


def compute_activations(logits: AllInOneOutput):
  activations_beat = torch.sigmoid(logits.logits_beat[0]).cpu().numpy()
  activations_downbeat = torch.sigmoid(logits.logits_downbeat[0]).cpu().numpy()
  activations_segment = torch.sigmoid(logits.logits_section[0]).cpu().numpy()
  activations_label = torch.softmax(logits.logits_function[0], dim=0).cpu().numpy()
  return {
    'beat': activations_beat,
    'downbeat': activations_downbeat,
    'segment': activations_segment,
    'label': activations_label,
  }


def expand_paths(paths: List[Path]):
  expanded_paths = set()
  for path in paths:
    if '*' in str(path) or '?' in str(path):
      matches = [Path(p) for p in glob(str(path))]
      if not matches:
        raise FileNotFoundError(f'Could not find any files matching {path}')
      expanded_paths.update(matches)
    else:
      expanded_paths.add(path)

  return sorted(expanded_paths)


def check_paths(paths: List[Path]):
  missing_files = []
  for path in paths:
    if not path.is_file():
      missing_files.append(str(path))
  if missing_files:
    raise FileNotFoundError(f'Could not find the following files: {missing_files}')


def rmdir_if_empty(path: Path):
  try:
    path.rmdir()
  except (FileNotFoundError, OSError):
    pass


def get_activation_output_path(
  json_output_path: Path,
  activation_info: Mapping[str, object],
) -> Path:
  fps = int(activation_info.get('fps', 100))
  kind = activation_info.get('activation_kind', 'raw_model_activation')

  if fps == 100 and kind == 'raw_model_activation':
    return json_output_path.with_suffix('.activ.npz')

  return json_output_path.with_suffix(f'.activ.{fps}fps.npz')


def save_results(
  results: Union[AnalysisResult, List[AnalysisResult]],
  out_dir: PathLike,
):
  if not isinstance(results, list):
    results = [results]

  out_dir = mkpath(out_dir)
  out_dir.mkdir(parents=True, exist_ok=True)
  for result in results:
    out_path = out_dir / result.path.with_suffix('.json').name
    result_dict = asdict(result)
    result_dict['path'] = str(result_dict['path'])

    activations = result_dict.pop('activations')
    activation_info = result_dict.get('activation_info')
    if activations is not None:
      if activation_info is None:
        raise RuntimeError('Activations exist but activation_info is missing')

      activation_path = get_activation_output_path(out_path, activation_info)
      np.savez(str(activation_path), **activations)
      activation_info['file'] = activation_path.name
      result.activation_info['file'] = activation_path.name
      result_dict['activation_info'] = activation_info
    else:
      result_dict.pop('activation_info', None)

    embeddings = result_dict.pop('embeddings')
    if embeddings is not None:
      np.save(str(out_path.with_suffix('.embed.npy')), embeddings)

    json_str = json.dumps(result_dict, indent=2)
    json_str = compact_json_number_array(json_str)
    out_path.with_suffix('.json').write_text(json_str)
