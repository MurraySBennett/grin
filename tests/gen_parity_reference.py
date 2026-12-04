"""
Generate the cross-language parity reference read by BOTH packages' test suites.

Run from the repo root:

    python tests/gen_parity_reference.py          # writes the artefact
    python tests/gen_parity_reference.py --check  # verify it is current, write nothing

Why this exists, and why it is a file rather than a printed block
-----------------------------------------------------------------
The manuscript and the site claim grintools (ONNX) and grin (TorchScript) agree.
Until 2026-09-29 the only check of that claim was a block of 34 constants pasted
by hand into packages/grin/tests/testthat/test-parity.R. Those constants were
produced from "the Python package" with no record of which weights were inside
it, and between 2026-08-25 and 2026-09-29 the weights inside it were the
PRE-release checkpoint. The constants and the bundled model therefore agreed with
each other, the test passed for six weeks, and both packages shipped the wrong
network. The paste step is the defect: it puts a human between the generator and
the assertion, and a human cannot be diffed.

So the reference is now an artefact under version control. Regenerating it is one
command, the change shows up in `git diff`, and nothing is retyped.

WHERE IT LIVES, and why it is not in tests/
-------------------------------------------
    packages/grin/inst/extdata/parity_reference.json

It has to ship INSIDE the R package. `R CMD check --as-cran` builds a tarball
from packages/grin/ alone -- the repo root does not exist in that environment, so
an artefact in tests/ would be unreachable and the R test would degrade to a
skip. Silent skipping is the failure mode this file exists to kill, so the
artefact lives where both readers can always reach it: shipped by the R package,
and read by the Python test over a repo-relative path.

WHAT IT PINS
------------
The full public-API output of grintools on each case, including the layers that
are implemented SEPARATELY in each language and which the graph-level test in
tests/test_runtime_parity.py therefore cannot see: interval construction, the
recalibration scaling, the construct probabilities, the direction-explicit
decision_* strings and the componentwise modal structure label.
"""
import argparse
import hashlib
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "packages", "grintools"))

import grintools as gt  # noqa: E402  (needs the path inserts above)

ARTEFACT = os.path.join(REPO, "packages", "grin", "inst", "extdata",
                        "parity_reference.json")

# Two matrices, each run through both interval paths.
#
# example_cm is the matrix in both packages' README, the roxygen examples and the
# quickstart -- the one a user meets first, so a divergence on it is the one that
# would actually be noticed and reported.
#
# thomas01a is the worked example in the paper (1012 trials, a real observer). It
# is here because it sits in a very different part of the input space: p_PI is
# ~7e-4 rather than ~0.85, which exercises the saturated tail of the construct
# heads, where two runtimes have the most room to disagree.
CASES = [
    {"name": "example_cm",
     "counts": [[71, 17, 9, 5],
                [20, 67, 5, 9],
                [13, 6, 63, 20],
                [5, 10, 15, 71]]},
    {"name": "thomas01a",
     "counts": [[83, 112, 47, 11],
                [38, 154, 28, 33],
                [15, 27, 117, 94],
                [6, 36, 75, 136]]},
]
# calibrated=True is pinned as well as False because the scale factors live in a
# recalibration.json that is DUPLICATED in both packages. That duplication is
# exactly what went wrong before: the release-era factors propagated to both
# packages while the weights did not, so every calibrated interval was wrong.
CALIBRATED = [False, True]
EVIDENCE_TOL = 0.5


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build():
    """Produce the artefact as a dict, from the bundled model only."""
    model_path = gt.default_model_path()
    with open(os.path.join(os.path.dirname(model_path), "model_provenance.json"),
              encoding="utf-8") as fh:
        sidecar = json.load(fh)

    # Belt and braces: grintools' own loader already verifies this on every
    # GrinOnnx init, but an artefact that records a hash it never checked is the
    # original bug in a new costume.
    actual = _sha256(model_path)
    if actual != sidecar["sha256"]:
        raise SystemExit(f"bundled model does not match its sidecar: {actual}")

    cases = []
    for spec in CASES:
        for calibrated in CALIBRATED:
            result, constructs = gt.infer(spec["counts"], calibrated=calibrated,
                                          evidence_tol=EVIDENCE_TOL)
            cases.append({
                "name": spec["name"],
                "calibrated": calibrated,
                "evidence_tol": EVIDENCE_TOL,
                "counts": spec["counts"],
                "trials": [int(sum(row)) for row in spec["counts"]],
                "expected": {
                    "params": [float(v) for v in result.params],
                    "std": [float(v) for v in result.std],
                    "std_raw": [float(v) for v in result.std_raw],
                    "scale": [float(v) for v in result.scale],
                    "ci_low": [float(v) for v in result.ci_low],
                    "ci_high": [float(v) for v in result.ci_high],
                    "p_corr": [float(v) for v in constructs["p_corr"]],
                    "p_PI": float(constructs["p_PI"]),
                    "p_sep_A": float(constructs["p_sep_A"]),
                    "p_sep_B": float(constructs["p_sep_B"]),
                    "decision_PI": constructs["decision_PI"],
                    "decision_sep_A": constructs["decision_sep_A"],
                    "decision_sep_B": constructs["decision_sep_B"],
                    "evidence_PI": bool(constructs["evidence_PI"]),
                    "evidence_sep_A": bool(constructs["evidence_sep_A"]),
                    "evidence_sep_B": bool(constructs["evidence_sep_B"]),
                    "model_class": result.model_class,
                },
            })

    return {
        "schema": 1,
        "generated_by": "tests/gen_parity_reference.py",
        "produced_by": {
            "package": "grintools",
            "version": gt.__version__,
            "runtime": "onnxruntime",
        },
        # The reader can tell which weights these numbers describe. Without this a
        # stale artefact is indistinguishable from a correct one.
        "model": {
            "file": sidecar["model_file"],
            "sha256": sidecar["sha256"],
            "version": sidecar["version"],
            "checkpoint_file": sidecar.get("checkpoint_file"),
            "checkpoint_sha256": sidecar.get("checkpoint_sha256"),
        },
        "param_names": list(gt.PARAM_NAMES),
        # Absolute, not relative. p_PI is ~7e-4 on thomas01a, where a relative
        # tolerance of this size would demand agreement to ~1e-9 and so fail on
        # nothing but noise. The measured ONNX-vs-TorchScript gap is ~1e-6.
        "tolerance": 1.0e-5,
        "cases": cases,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Generate or verify the cross-language parity reference.")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if the artefact on disk is not what this "
                         "run would write; do not modify it")
    args = ap.parse_args()

    fresh = build()
    text = json.dumps(fresh, indent=2) + "\n"

    if args.check:
        if not os.path.exists(ARTEFACT):
            raise SystemExit(f"missing artefact: {ARTEFACT}\n"
                             "Run: python tests/gen_parity_reference.py")
        with open(ARTEFACT, encoding="utf-8") as fh:
            on_disk = fh.read()
        if on_disk != text:
            raise SystemExit(
                f"{ARTEFACT} is out of date with the bundled model.\n"
                "Run: python tests/gen_parity_reference.py -- then review the diff.")
        print(f"up to date: {ARTEFACT}")
        return

    os.makedirs(os.path.dirname(ARTEFACT), exist_ok=True)
    with open(ARTEFACT, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(f"wrote {ARTEFACT}")
    print(f"  model   {fresh['model']['file']}  v{fresh['model']['version']}")
    print(f"  sha256  {fresh['model']['sha256']}")
    print(f"  cases   {len(fresh['cases'])}")
    print("Review the diff before committing: a change here means the numbers "
          "both packages are held to have moved.")


if __name__ == "__main__":
    main()
