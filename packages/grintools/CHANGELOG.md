# Changelog

## 0.1.1

First release published to PyPI. 0.1.0 was built and tagged but never uploaded,
so for anyone installing with `pip` this is the first version that exists;
`pip install grintools` resolves from here on.

**The bundled weights changed, and every number this package returns changed with
them.** 0.1.0 bundled the 2026-08-12 pre-release checkpoint while the web
application served the released v1.0.0 network. 0.1.1 bundles v1.0.0 (exported
from `npe_model.pt`, sha256 `0f9deae1…fc0`). Results from 0.1.0 are not
comparable with results from this version; cite the version you ran.

* **Fixed:** `infer(..., calibrated=True)` returned wrong intervals in 0.1.0. The
  release-era recalibration factors had been propagated into the package while
  the weights had not, so the correction was applied to a network it was not
  fitted on. Point estimates were unaffected; stated uncertainty was not.
* **Added:** `grintools.onnx.verify_bundled_model()`, a `verify=True` keyword on
  `GrinOnnx` and a `.provenance` attribute. Each release now ships
  `models/model_provenance.json` recording the artefact hash, the release version
  and the training checkpoint's hash, and loading a bundled model whose bytes do
  not match it raises `RuntimeError` instead of silently inferring from the wrong
  network. This is the check whose absence let the above ship.
* **Added:** the numerical agreement with the R package `grin` is now pinned by a
  generated artefact both packages' test suites read, covering the construct
  probabilities, the interval construction and the recalibration scaling rather
  than the trained graph alone. It previously rested on constants pasted by hand
  into the R test suite, which is how the 0.1.0 weights passed their own
  parity test.
* **Packaging:** licence metadata moved to the PEP 639 `license`/`license-files`
  fields, so the build no longer emits deprecation warnings and the wheel records
  `License-Expression: MIT`. Added a `Changelog` project URL. README links are now
  absolute, because relative links do not resolve on the PyPI project page.

No change to the signatures of `infer()`, `to_confusion()`, `describe()` or
`default_model_path()`, to the stopping-rule API, to the plotting functions, or to
the `grin-fit` command line.

## 0.1.0

Initial release. Amortised, uncertainty-calibrated GRT inference from a 2x2
identification confusion matrix, wrapping a trained network shipped as an ONNX
graph. Runtime dependencies are numpy and onnxruntime only; torch is not
required to use the package.

* `infer()`, `to_confusion()`, `describe()`, `default_model_path()`.
* Construct outputs report direction explicitly: `decision_PI`,
  `decision_sep_A` and `decision_sep_B` each take the value `"for"`,
  `"against"` or `"undecided"`, with the width of the undecided band set by
  `evidence_tol`. The older `evidence_*` flags are retained, but they encode
  only whether the evidence was decisive, not its direction.
* Structure labels are reported as the *componentwise modal structure*: the
  mode of each head taken separately, not the mode of a jointly normalised
  twelve-class posterior.
* Stopping-rule API: `Target`, `Criterion`, `Decision`.
* `grin-fit` command-line entry point.
* Optional extras: `[plot]` for the individual and group reporting figures,
  `[train]` to re-export the ONNX graph from the trained weights.
