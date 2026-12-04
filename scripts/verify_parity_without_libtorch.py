#!/usr/bin/env python3
"""
Verify R/Python parity on a machine with no libtorch.

    python scripts/verify_parity_without_libtorch.py

WHY THIS EXISTS
---------------
The full R-side parity test (packages/grin/tests/testthat/test-parity.R) needs
R's `torch` with libtorch installed -- a separate ~2 GB download that is awkward
or unavailable on some machines, including the author's NixOS laptop. Without it
that test does not fail; it SKIPS. A skipped parity test looks identical to a
passing one in a terminal, which is how this project previously shipped the wrong
network for six weeks.

This script closes most of that gap locally, using Python's torch (a normal pip
install) instead of R's:

  step 1  run the R package's own TorchScript graph, through Python torch, on
          every matrix pinned in the parity artefact
  step 2  feed those raw graph outputs to the R package's own post-graph
          functions -- .grin_scales(), .construct_decision(), .class_label() and
          grin_infer()'s interval arithmetic, sourced from R/model.R -- and
          compare the result, field by field, against the artefact

WHAT IT DOES AND DOES NOT COVER
-------------------------------
Covered: the shipped TorchScript weights, and the whole R post-processing layer,
which is written twice (once in R/model.R, once in grintools/onnx.py) and is
therefore the layer tests/test_runtime_parity.py -- a graph-to-graph comparison
-- cannot see at all.

NOT covered: the tensor plumbing inside grin_infer() itself (building the
torch_tensor inputs and reading the outputs back with as.numeric). That needs
real libtorch and is exercised by the `r-package` job in CI.

So this is a strong local check, not a substitute for the CI run. It prints what
it verified and what it did not, and exits non-zero on any mismatch.

Requirements: R with jsonlite, and Python with torch (`pip install torch`).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ARTEFACT = os.path.join(REPO, "packages", "grin", "inst", "extdata",
                        "parity_reference.json")
R_MODEL = os.path.join(REPO, "packages", "grin", "inst", "models",
                       "npe_model_ts.pt")

# Executed by Rscript. Everything numeric below is the R package's own code; this
# wrapper only supplies the graph outputs that libtorch would otherwise produce.
R_SCRIPT = r'''
suppressWarnings({
  # .grin_recalibration() resolves its data with system.file(package = "grin"),
  # which needs an installed package. Point it at the source tree instead.
  real_system_file <- base::system.file
  system.file <- function(..., package = "base") {
    if (identical(package, "grin")) return(file.path(Sys.getenv("GRIN_INST"), ...))
    real_system_file(..., package = package)
  }
  source(file.path(Sys.getenv("GRIN_R"), "constants.R"))
  source(file.path(Sys.getenv("GRIN_R"), "model.R"))
})

raw <- jsonlite::fromJSON(Sys.getenv("GRIN_RAW"), simplifyVector = FALSE)
ref <- jsonlite::fromJSON(Sys.getenv("GRIN_REF"), simplifyVector = FALSE)
tol <- as.numeric(ref$tolerance)
by_name <- setNames(raw, vapply(raw, function(x) x$name, ""))

worst <- 0; nnum <- 0; nlab <- 0; mismatch <- character()

for (case in ref$cases) {
  g <- by_name[[case$name]]
  mean   <- as.numeric(unlist(g$mean));   std   <- as.numeric(unlist(g$std))
  p_corr <- as.numeric(unlist(g$p_corr)); p_sep <- as.numeric(unlist(g$p_sep))
  p_pi <- p_corr[1]; p_a <- p_sep[1]; p_b <- p_sep[2]
  etol <- as.numeric(case$evidence_tol); band <- 0.5 - etol / 2

  ## ---- R's own post-graph layer, composed as grin_infer() composes it ----
  scale <- .grin_scales(isTRUE(case$calibrated))
  std_c <- std * scale
  got <- list(params = mean, std = std_c, std_raw = std, scale = scale,
              ci_low = mean - 1.645 * std_c, ci_high = mean + 1.645 * std_c,
              p_corr = p_corr, p_PI = p_pi, p_sep_A = p_a, p_sep_B = p_b)
  lbl <- list(decision_PI    = .construct_decision(p_pi, etol),
              decision_sep_A = .construct_decision(p_a, etol),
              decision_sep_B = .construct_decision(p_b, etol),
              model_class    = .class_label(p_corr, p_a, p_b))
  flg <- list(evidence_PI    = abs(p_pi - 0.5) > band,
              evidence_sep_A = abs(p_a - 0.5) > band,
              evidence_sep_B = abs(p_b - 0.5) > band)
  ## -----------------------------------------------------------------------

  e <- case$expected
  case_worst <- 0
  for (f in names(got)) {
    want <- as.numeric(unlist(e[[f]]))
    if (length(want) != length(got[[f]])) {
      mismatch <- c(mismatch, sprintf("%s/%s length %d vs %d", case$name, f,
                                      length(got[[f]]), length(want)))
      next
    }
    d <- max(abs(got[[f]] - want))
    worst <- max(worst, d); case_worst <- max(case_worst, d); nnum <- nnum + 1
    if (!(d < tol)) mismatch <- c(mismatch, sprintf("%s/%s %.3e >= %.0e",
                                                    case$name, f, d, tol))
  }
  for (f in names(lbl)) {
    nlab <- nlab + 1
    if (!identical(lbl[[f]], e[[f]]))
      mismatch <- c(mismatch, sprintf("%s/%s %s vs %s", case$name, f,
                                      lbl[[f]], e[[f]]))
  }
  for (f in names(flg)) {
    nlab <- nlab + 1
    if (!identical(isTRUE(flg[[f]]), isTRUE(e[[f]])))
      mismatch <- c(mismatch, sprintf("%s/%s", case$name, f))
  }

  cat(sprintf("  %-11s calibrated=%-5s worst|diff|=%.3e  %-24s decision_PI=%s\n",
              case$name, case$calibrated, case_worst, lbl$model_class,
              lbl$decision_PI))
}

cat(sprintf("\n  %d numeric fields and %d labels/flags over %d cases\n",
            nnum, nlab, length(ref$cases)))
cat(sprintf("  worst |diff| = %.3e  (tolerance %.0e)\n", worst, tol))
if (length(mismatch)) {
  cat("\nMISMATCH:\n"); cat(paste0("  ", mismatch, collapse = "\n"), "\n")
  quit(status = 1)
}
cat("\n  PASS: R's post-processing reproduces the Python reference on every field.\n")
'''


def main():
    if not shutil.which("Rscript"):
        sys.exit("Rscript not found: this check needs R with the jsonlite package.")
    try:
        import torch
    except ImportError:
        sys.exit("Python torch not found: pip install torch (CPU build is enough).")

    with open(ARTEFACT, encoding="utf-8") as fh:
        ref = json.load(fh)

    print(f"artefact : {os.path.relpath(ARTEFACT, REPO)}", flush=True)
    print(f"model    : {ref['model']['file']} v{ref['model']['version']}, "
          f"checkpoint {ref['model']['checkpoint_sha256'][:12]}...", flush=True)
    print(f"\nstep 1 - running the R package's TorchScript graph "
          f"({os.path.relpath(R_MODEL, REPO)}) through Python torch", flush=True)

    ts = torch.jit.load(R_MODEL).eval()
    raw, seen = [], set()
    for case in ref["cases"]:
        if case["name"] in seen:
            continue                       # graph output does not depend on `calibrated`
        seen.add(case["name"])
        flat = [v for row in case["counts"] for v in row]
        counts = torch.tensor([flat], dtype=torch.float32)
        trials = counts.reshape(1, 4, 4).sum(-1)
        with torch.no_grad():
            mean, std, p_corr, p_sep = ts(counts, trials)
        raw.append({"name": case["name"], "mean": mean[0].tolist(),
                    "std": std[0].tolist(), "p_corr": p_corr[0].tolist(),
                    "p_sep": p_sep[0].tolist()})
    print(f"         {len(raw)} matrices evaluated", flush=True)

    print("\nstep 2 - feeding those outputs to R/model.R's own post-graph functions", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw_path = os.path.join(tmp, "r_graph_raw.json")
        with open(raw_path, "w", encoding="utf-8") as fh:
            json.dump(raw, fh)
        env = dict(os.environ,
                   GRIN_RAW=raw_path,
                   GRIN_REF=ARTEFACT,
                   GRIN_R=os.path.join(REPO, "packages", "grin", "R"),
                   GRIN_INST=os.path.join(REPO, "packages", "grin", "inst"))
        proc = subprocess.run(["Rscript", "-e", R_SCRIPT], env=env, cwd=REPO)

    print("\nNOT covered here: grin_infer()'s own tensor plumbing, which needs real\n"
          "libtorch. That is exercised by the `r-package` job in CI.", flush=True)
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
