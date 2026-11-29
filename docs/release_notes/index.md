# Release notes

All versions of this package are documented in this file. This format is based on [Keep a Changelog],
and this project adheres
to [Semantic Versioning]. Full commit history is available in the
[commit logs](https://github.com/Yoseflab/harreman/commits/).

## Version 0.1

### Unreleased

#### New Features
- `compute_cell_communication` and `compute_ct_cell_communication` accept `umi_counts_obs_key`, as
  `compute_local_autocorrelation` already did, to use the full per-cell library size (e.g. `"total_counts"`) in the
  `danb`, `normal` and `bernoulli` models. The key is stored in `adata.uns`, so the interacting-cell scores and the
  result tables use the same library size.
- A `UserWarning` is emitted when the library size is the sum over a restricted set of analysed genes and enters a
  model: Hotspot with `genes`, `use_metabolic_genes` or `database_varm_key` (as in
  `apply_gene_filtering(autocorrelation_filt=True)`), the parametric cell-cell communication test, and the centered
  permutation test (`center_counts_for_np_test=True`). That sum can track the tested genes and depends on the rest
  of the interaction database. The default is unchanged and results are identical to 0.1.4 unless
  `umi_counts_obs_key` is passed.

### 0.1.4

#### Bug Fixes
- Fixed import of `_get_mean_var` in `harreman.vision.signature`
- Fixed `cohens_d` in `harreman.tools.cell_communication`: replaced `prange` with `range` to resolve parallelism issue

#### New Features
- Added `harreman.vision.utils` module with shared utility functions

#### Documentation
- Updated DestVI data loading in tutorials for Slide-seq lung, Visium colon, CD4 T cells, and spatial data notebooks
- Upgraded ReadTheDocs build environment from Ubuntu 20.04 to 24.04
- Fixed documentation dependencies and removed deprecated `hoverxref` extension

### 0.1.3

First official release of Harreman after preprint publication.

### 0.1.2

First major release of Harreman before preprint publication.

### 0.1.1

Initial version.

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[Semantic Versioning]: https://semver.org/spec/v2.0.0.html
