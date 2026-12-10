# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `just` command for running forecast projection, running-total projection. ([@brews](https://github.com/brews), [PR#86](https://github.com/ClimateImpactLab/poreallas/pull/86))
- Add `operations/` notebook to save bucket data locally. ([@ezuetell](https://github.com/ezuetell), [PR#87](https://github.com/ClimateImpactLab/poreallas/pull/87))
- New plots and functionality to validation notebook in `operations/`. ([@ezuetell](https://github.com/ezuetell), [PR#87](https://github.com/ClimateImpactLab/poreallas/pull/87))


### Changed

- Forecast projections and `operations/` notebooks now use initial month and year set with `POREALLAS_FORECAST_INITIAL_MONTH` and `POREALLAS_FORECAST_INITIAL_YEAR` environment variables. ([@brews](https://github.com/brews), [@ezuetell](https://github.com/ezuetell), [PR#87](https://github.com/ClimateImpactLab/poreallas/pull/87), [PR#86](https://github.com/ClimateImpactLab/poreallas/pull/86))

## [0.10.0] - 2026-12-08

### Changed

- Updated notebooks and scripts to use new December, 2026 ECMWF forecast by default. ([@brews](https://github.com/brews), [PR#82](https://github.com/ClimateImpactLab/poreallas/pull/82))
- Migrate Jupyter notebooks in `scripts/` to Python scripts. ([@ezuetell](https://github.com/ezuetell), [PR#83](https://github.com/ClimateImpactLab/poreallas/pull/83), [PR#84](https://github.com/ClimateImpactLab/poreallas/pull/84))
- Minor update to README.

## [0.9.0] - 2026-11-17

### Added

- Extension of projection analysis to create running mortality totals, with tools for quick validation. ([@ezuetell](https://github.com/ezuetell), [PR#46](https://github.com/ClimateImpactLab/poreallas/pull/46), [PR#73](https://github.com/ClimateImpactLab/poreallas/pull/73), [PR#79](https://github.com/ClimateImpactLab/poreallas/pull/79), [PR#80](https://github.com/ClimateImpactLab/poreallas/pull/80))

### Changed

- Update scripts to use new November ECMWF forecasts by default. ([@brews](https://github.com/brews), [PR#79](https://github.com/ClimateImpactLab/poreallas/pull/79))
- Package the utils/ modules to fix sensitive utils imports in notebooks. ([@brews](https://github.com/brews), [PR#74](https://github.com/ClimateImpactLab/poreallas/pull/74))

## [0.8.0] - 2026-10-27

### Changed

- Significant analysis notebook and utils module cleanup. Updates to standard error and "global" calculations. ([@ezuetell](https://github.com/ezuetell), [PR#71](https://github.com/ClimateImpactLab/poreallas/pull/71))
- Update scripts and analysis for preliminary October forecast projection. ([@brews](https://github.com/brews), [PR#69](https://github.com/ClimateImpactLab/poreallas/pull/69))
- Run using 100 gamma samples by default, adding chunks to scripts/05-project_effects.py to handle larger gamma samples. ([@ezuetell](https://github.com/ezuetell), [@brews](https://github.com/brews), [PR#68](https://github.com/ClimateImpactLab/poreallas/pull/68), [PR#70](https://github.com/ClimateImpactLab/poreallas/pull/70))
- Improvements to functionality, structure, and validation. May cause some backwards compatibility issues with existing analysis notebooks. ([@ezuetell](https://github.com/ezuetell), [PR#67](https://github.com/ClimateImpactLab/poreallas/pull/67))
- Format update to keep the ruff >= v0.16.0 overlords happy. ([@brews](https://github.com/brews), [PR#65](https://github.com/ClimateImpactLab/poreallas/pull/65))

## [0.7.0] - 2026-09-09

### Changed

- Add `/fixed_beta` to output data store from `scripts/05-project_effects.py`. ([@brews](https://github.com/brews), [PR#63](https://github.com/ClimateImpactLab/poreallas/pull/63))
- Update scripts to use new September ECMWF forecasts by default. ([@brews](https://github.com/brews), [PR#62](https://github.com/ClimateImpactLab/poreallas/pull/62))

## [0.6.0] - 2026-09-03

### Added

- Progress bar for forecast QDM script. ([@brews](https://github.com/brews), [PR#54](https://github.com/ClimateImpactLab/poreallas/pull/54))
- Testing for tas monthly histogram region extraction. ([@brews](https://github.com/brews), [PR#48](https://github.com/ClimateImpactLab/poreallas/pull/48))

### Changed

- BREAKING: Tidy, move parsing from project effects scripts to parsing scripts. ([@brews](https://github.com/brews), [PR#57](https://github.com/ClimateImpactLab/poreallas/pull/57), [PR#58](https://github.com/ClimateImpactLab/poreallas/pull/58), [PR#59](https://github.com/ClimateImpactLab/poreallas/pull/59), [PR#60](https://github.com/ClimateImpactLab/poreallas/pull/60))
- BREAKING: Add one to GDPpc before log transfromation to avoid dividing by zero. ([@brews](https://github.com/brews), [PR#55](https://github.com/ClimateImpactLab/poreallas/pull/55))
- BREAKING: Rename pre-processing scripts for consistency, clarity. ([@brews](https://github.com/brews), [PR#53](https://github.com/ClimateImpactLab/poreallas/pull/53))
- BREAKING: Write parsed gamma, weights, socioeconomics with consolitdated metadata. ([@brews](https://github.com/brews), [PR#56](https://github.com/ClimateImpactLab/poreallas/pull/56))
- General documentation improvement, updates. ([@brews](https://github.com/brews), [PR#36](https://github.com/ClimateImpactLab/poreallas/pull/36))
- Minor improvements to script readability. ([@brews](https://github.com/brews), [7d008e9](https://github.com/ClimateImpactLab/poreallas/commit/7d008e93efe9a044a57aba2ac52fb3f2a29630de))

### Removed

- Remove cruft FuzzyGridWeightingExtractor. ([@brews](https://github.com/brews), [PR#44](https://github.com/ClimateImpactLab/poreallas/pull/44))

## [0.5.2] - 2026-08-27

### Fixed

- Use sampled gamma in projected effects script to align with preliminary analysis. ([@brews](https://github.com/brews), [PR#40](https://github.com/ClimateImpactLab/poreallas/pull/40))

## [0.5.1] - 2026-08-25

### Fixed

- Script parameters, documentation used May projection settings, updated to August projection settings. ([@brews](https://github.com/brews), [PR#32](https://github.com/ClimateImpactLab/poreallas/pull/32))
- Use 100 quantiles in QDM by default, to align with preliminary analysis. ([@brews](https://github.com/brews), [PR#34](https://github.com/ClimateImpactLab/poreallas/pull/34))
- Forecast bias adjustment failing when forecast extends into new year. ([@brews](https://github.com/brews), [PR#31](https://github.com/ClimateImpactLab/poreallas/pull/31))
- GMFD extreme value cleaning moved so applies to all subsequent steps, not just ERA5 bias adjustment. ([@brews](https://github.com/brews), [PR#28](https://github.com/ClimateImpactLab/poreallas/pull/28))

## [0.5.0] - 2026-08-24

### Changed

- Update scripts and analysis for preliminary August forecast projection. ([@ezuetell](https://github.com/ezuetell), [PR#23](https://github.com/ClimateImpactLab/poreallas/pull/23))

## [0.4.0] - 2026-08-22

### Added

- Add preliminary analysis of May forecast and projection with QDM. ([@ezuetell](https://github.com/ezuetell), [PR#21](https://github.com/ClimateImpactLab/poreallas/pull/21))

### Changed

- BREAKING: Rewrite forecast download, climate data parsing, adding QDM bias correction and "noleap" calendar. ([@brews](https://github.com/brews), [PR#17](https://github.com/ClimateImpactLab/poreallas/pull/17))

## [0.3.0] - 2026-08-20

### Added

- Add preliminary analysis. ([@ezuetell](https://github.com/ezuetell), [PR#18](https://github.com/ClimateImpactLab/poreallas/pull/18))

## [0.2.0] - 2026-07-27

### Added

- Add prototype scripts for GMFD bias adjustment to ERA5 baseline and forecast ensemble projects. ([@kemccusker](https://github.com/kemccusker), [PR#13](https://github.com/ClimateImpactLab/poreallas/pull/13))

## [0.1.0] - 2026-07-24

- Initial running prototype.

[Unreleased]: https://github.com/climateimpactlab/poreallas/compare/v0.10.0...HEAD
[0.10.0]: https://github.com/climateimpactlab/poreallas/compare/v0.9.0...v0.10.0
[0.9.0]: https://github.com/climateimpactlab/poreallas/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/climateimpactlab/poreallas/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/climateimpactlab/poreallas/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/climateimpactlab/poreallas/compare/v0.5.2...v0.6.0
[0.5.2]: https://github.com/climateimpactlab/poreallas/compare/v0.5.1...v0.5.2
[0.5.1]: https://github.com/climateimpactlab/poreallas/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/climateimpactlab/poreallas/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/climateimpactlab/poreallas/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/climateimpactlab/poreallas/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/climateimpactlab/poreallas/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/climateimpactlab/poreallas/releases/tag/v0.1.0
