# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Optional task-aware activation export below 100 FPS via `--activ-fps`, including explicit second-based timestamps,
  Gaussian event channels, overlap-averaged label probabilities, and activation metadata.
- Configurable event Gaussian width via `--event-sigma-ms`.

### Fixed

- Cache completeness checks now account for requested activation artifacts, FPS metadata, event sigma, and embeddings.

### Compatibility

- `allin1 --activ` still writes the official raw 100 FPS `.activ.npz` artifact, and legacy results remain loadable.

## [1.1.0] - 2023-10-10

### Added

- Training code and instructions.

[unreleased]: https://github.com/mir-aidj/all-in-one/compare/v1.1.0...HEAD
[1.1.0]: https://github.com/olivierlacan/keep-a-changelog/compare/v1.0.3...v1.1.0
