import argparse
import math
import torch

from pathlib import Path
from .analyze import analyze


def make_parser():
  cwd = Path.cwd()
  parser = argparse.ArgumentParser()
  parser.add_argument('paths', nargs='+', type=Path, default=[], help='Path to tracks')
  parser.add_argument('-o', '--out-dir', type=Path, default=cwd / './struct',
                      help='Path to a directory to store analysis results (default: ./struct)')
  parser.add_argument('-v', '--visualize', action='store_true', default=False,
                      help='Save visualizations (default: False)')
  parser.add_argument('--viz-dir', type=str, default=cwd / 'viz',
                      help='Directory to save visualizations if -v is provided (default: ./viz)')
  parser.add_argument('-s', '--sonify', action='store_true', default=False,
                      help='Save sonifications (default: False)')
  parser.add_argument('--sonif-dir', type=str, default=cwd / 'sonif',
                      help='Directory to save sonifications if -s is provided (default: ./sonif)')
  parser.add_argument('-a', '--activ', action='store_true',
                      help='Save frame-level activations (default: False)')
  parser.add_argument('--activ-fps', type=int, default=100,
                      help='Output FPS for activations. 100 preserves official raw activations; values below 100 use task-aware post-processing (default: 100)')
  parser.add_argument('--event-sigma-ms', type=float, default=None,
                      help='Gaussian sigma in milliseconds for task-aware beat, downbeat, and segment events (default: half of one target frame)')
  parser.add_argument('-e', '--embed', action='store_true',
                      help='Save frame-level embeddings (default: False)')
  parser.add_argument('-m', '--model', type=str, default='harmonix-all',
                      help='Name of the pretrained model to use (default: harmonix-all)')
  parser.add_argument('-d', '--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                      help='Device to use (default: cuda if available else cpu)')
  parser.add_argument('-k', '--keep-byproducts', action='store_true',
                      help='Keep demixed audio files and spectrograms (default: False)')
  parser.add_argument('--demix-dir', type=Path, default=cwd / 'demix',
                      help='Path to a directory to store demixed tracks (default: ./demix)')
  parser.add_argument('--spec-dir', type=Path, default=cwd / 'spec',
                      help='Path to a directory to store spectrograms (default: ./spec)')
  parser.add_argument('--overwrite', action='store_true', default=False,
                      help='Overwrite existing files (default: False)')
  parser.add_argument('--no-multiprocess', action='store_true', default=False,
                      help='Disable multiprocessing (default: False)')

  return parser


def main():
  parser = make_parser()
  args = parser.parse_args()

  if not args.paths:
    raise ValueError('At least one path must be specified.')

  if args.activ_fps <= 0:
    parser.error('--activ-fps must be positive')
  if args.activ_fps > 100:
    parser.error('--activ-fps currently cannot be greater than 100')
  if args.activ_fps != 100 and not args.activ:
    parser.error('--activ-fps requires --activ')
  if args.event_sigma_ms is not None:
    if not math.isfinite(args.event_sigma_ms) or args.event_sigma_ms <= 0:
      parser.error('--event-sigma-ms must be finite and positive')
    if not args.activ:
      parser.error('--event-sigma-ms requires --activ')

  assert args.out_dir is not None, 'Output directory must be specified with --out-dir'

  analyze(
    paths=args.paths,
    out_dir=args.out_dir,
    visualize=args.viz_dir if args.visualize else False,
    sonify=args.sonif_dir if args.sonify else False,
    model=args.model,
    device=args.device,
    include_activations=args.activ,
    include_embeddings=args.embed,
    activation_fps=args.activ_fps,
    event_sigma_ms=args.event_sigma_ms,
    demix_dir=args.demix_dir,
    spec_dir=args.spec_dir,
    keep_byproducts=args.keep_byproducts,
    overwrite=args.overwrite,
    multiprocess=not args.no_multiprocess,
  )

  print(f'=> Analysis results are successfully saved to {args.out_dir}')


if __name__ == '__main__':
  main()
