# grin 0.1.1

**The bundled weights changed, and every number this package returns changed with
them.** 0.1.0 bundled the 2026-08-12 pre-release checkpoint while the web
application served the released v1.0.0 network. 0.1.1 bundles v1.0.0 (TorchScript
export of `npe_model.pt`, sha256 `0f9deae1...fc0`). Results from 0.1.0 are not
comparable with results from this version; cite the version you ran.

* Fixed: `grin_infer(..., calibrated = TRUE)` returned wrong intervals in 0.1.0.
  The release-era recalibration factors had been propagated into the package
  while the weights had not, so the correction was applied to a network it was
  not fitted on. Point estimates were unaffected; stated uncertainty was not.
* Fixed: recalibration no longer degrades silently. It sat behind a
  `requireNamespace("jsonlite")` guard, so with `jsonlite` absent
  `calibrated = TRUE` quietly returned raw intervals. `jsonlite` has moved from
  Suggests to Imports and the guard is gone.
* Added: `grin_model()` verifies the bundled model against
  `inst/models/model_provenance.json` and errors on a mismatch rather than
  inferring from the wrong network. A user-supplied `path` is exempt. `digest` is
  a new import.
* Added: numerical agreement with the Python `grintools` package is now pinned by
  `inst/extdata/parity_reference.json`, a generated artefact both packages' test
  suites read. It covers the construct probabilities, the interval construction
  and the recalibration scaling, not just the trained graph. It previously rested
  on constants pasted by hand into `tests/testthat/test-parity.R`, which is how
  the 0.1.0 weights passed their own parity test.

No change to the exported API: no function added, renamed or removed, and no
default argument changed.

# grin 0.1.0

* Initial release: native R inference for GRIN via the `torch` package
  (TorchScript), numerically verified against the Python `grintools` package.
* `grin_infer()`, `grin_to_confusion()`, `grin_describe()`.
* Construct outputs report direction explicitly: `decision_PI`,
  `decision_sep_A` and `decision_sep_B` each take the value `"for"`,
  `"against"` or `"undecided"`, with the width of the undecided band set by
  `evidence_tol`. The older `evidence_*` flags are retained, but they encode
  only whether the evidence was decisive, not its direction.
* Structure labels are reported as the *componentwise modal structure*: the
  mode of each head taken separately, not the mode of a jointly normalised
  twelve-class posterior.
* Stopping-rule API: `grin_criterion()`, `grin_target_precision()`,
  `grin_target_probability()`, `grin_evaluate()`, `grin_stop_on_precision()`.
* Plotting: individual (`grin_plot_space()`, `grin_plot_params()`,
  `grin_plot_constructs()`, `grin_plot_bias()`, `grin_plot_diagnostics()`) and
  group-level (`grin_plot_space_group()`, `grin_plot_params_group()`,
  `grin_plot_model_classes()`, `grin_plot_precision_group()`,
  `grin_plot_bias_group()`) reporting, plus `grin_tidy()`.
