# Release runbook — models to the site, numbers to the manuscript

One pipeline run produces artifacts with three different jobs. They are handled
differently, and the difference is about **role**, not size or regenerability
(regenerating anything invalidates everything downstream, so nothing here is
actually cheap to redo):

| tier | what | where it lives | why |
|---|---|---|---|
| 1 | site payload — `web/assets/models/*/{*.onnx,manifest.json}` | **git**, ~1 MB total | ships to S3; must be integrity-checked |
| 2 | manuscript evidence — `results/validation/*.json`, `results/*.json`, `results/mle_fits/*.csv`, `results/manuscript/**` | **git**, small + diffable | backs a number in the paper; `git log` must be able to answer "where does this come from" |
| 3 | bulk — checkpoints, `training_history/`, `data/simulated/`, exploratory `results/figures/` | **never git**; one archive to OSF | backs neither; recorded by hash so it can be dropped |

Git LFS is deliberately not used. The repo is public, so LFS bandwidth is metered
and billable, a plain `git clone` breaks for anyone without the extension, and the
tier-1 payload is about 1 MB — it solves a problem this project does not have.

The tool that makes tier 3 genuinely droppable is `results/run_manifest.json`:
one file per run recording the git commit, the machine, the config, and the
sha256 of **every** artifact including the bulk. Without it, "these figures are
regenerable" is a claim; with it, it is a fact you can check.

---

## Two invariants the tooling now enforces

**1. `.onnx` filenames carry a version.** `.github/workflows/deploy.yaml` ships
`.onnx` with `max-age=31536000, immutable`. CloudFront invalidation clears the CDN
edge but never a visitor's own browser cache. Overwriting `npe_model.onnx` in
place therefore leaves returning visitors silently running the previous release
for up to a year, with no error anywhere. `scripts/export_onnx.py --install`
writes `npe_model.v<version>.onnx` and points the manifest at it;
`grin-model.js` loads `${dir}/${mf.file}`, so nothing else needs to know the name.
CI rejects an unversioned filename.

**2. `artifact_sha256` is computed, never typed.** A hand-copied hash that
silently stops matching its file is worse than no hash, because it looks like
verification. `--install` computes it; the deploy workflow recomputes it and
refuses to upload on a mismatch, and also cross-checks the shipped weights
against `results/run_manifest.json`.

---

## The run

Do the compute-side steps **on the lab GPU machine**, driven from the laptop
through the VS Code tunnel terminal — the artifacts are there, and there is no
reason to move gigabytes to move a manifest. The laptop stays the control plane.

Work on a branch. Pushing the CI gate to `main` while the placeholder manifests
are still in place makes every deploy fail until the real weights land; a branch
lets the tooling and the weights arrive in `main` together, as one green deploy.

### 0. Laptop — publish the tooling to a branch

```bash
git checkout -b release/v1.0.0
git add -A && git commit -m "release: provenance tooling and deploy integrity gate"
git push -u origin release/v1.0.0
```

### 1. Lab machine — pick up the branch

```bash
cd <repo>
git fetch origin && git checkout release/v1.0.0
git status                      # must be clean before exporting; see step 3
```

### 2. Lab machine — export and install the weights

Choose the version once and use it for both models. `--status preview` is
available if the RT model is shipping as explicitly experimental rather than as a
release (see "Deciding the RT model's status" below).

```bash
python scripts/export_onnx.py         --install --version 1.0.0
python scripts/export_onnx.py --rt    --install --version 1.0.0
python scripts/export_torchscript.py  --install --version 1.0.0
```

Each prints the installed path, the sha256, the manifest transition, and any
superseded `.onnx` it pruned. The pruning matters: without it every release
doubles the repo's model payload and the S3 `--delete` sync keeps shipping dead
files.

**The third line is not optional.** Until 2026-09-29 this section ran only the
two `export_onnx.py` lines, whose sole install target is `web/assets/models/`.
The weights vendored by the two distributed packages were copied in by hand, and
at the v1.0.0 release nobody did: both packages kept serving the 2026-08-12
pre-release checkpoint for six weeks while the site served v1.0.0 — with the
release-era `recalibration.json`, which *was* propagated, layered on top, so
every `calibrated=True` interval they returned was wrong. The only visible
symptom was a worked example in the manuscript that no user could reproduce.

`export_onnx.py --install` now also writes into `packages/grintools/` and both
exporters write a `model_provenance.json` beside the weights, recording the
artefact hash, the version, and the training checkpoint's hash. Both packages
verify that sidecar when they load a model, and
`pytest tests/test_runtime_parity.py` asserts that the two packages were built
from the same checkpoint and that the ONNX and TorchScript graphs agree. Run it
before tagging:

```bash
pytest tests/test_runtime_parity.py -v
```

### 3. Lab machine — promote the manuscript figures

`results/figures/` is bulk and stays untracked. The figures that actually appear
in the paper, **and the CSVs they are drawn from**, go in `results/manuscript/`,
which is tracked.

```bash
mkdir -p results/manuscript
cp results/figures/<the ones in the paper>.png results/manuscript/
cp <the tables behind them>.csv               results/manuscript/
```

This is the step that makes the laptop self-sufficient for writing: with a CSV
per figure in git, figures can be redrawn locally with no GPU and no bulk
transfer, and a reviewer's question about a number has a `git log` answer.

### 4. Lab machine — build the run manifest and the archives

```bash
git add -A && git commit -m "release: v1.0.0 weights, validation, manuscript figures"

python scripts/release_bundle.py --version 1.0.0 --label manuscript-final \
    --notes "full manuscript-ready pipeline" --bulk
```

This writes `results/run_manifest.json`, a small tier-1+2 bundle, and (with
`--bulk`) the tier-3 archive. It **refuses to run on a dirty tree** — a release
built from uncommitted code records a commit that does not describe the code that
produced it, which makes every later provenance claim false in a way nothing can
detect afterwards. Commit first; `--allow-dirty` exists only for emergencies and
records the dirty file list in the manifest.

```bash
git add results/run_manifest.json
git commit -m "release: record run manifest" && git push
```

### 5. Lab machine — archive the bulk

Upload `grin-bulk-<run_id>.tar.gz` to OSF from the lab machine (it is going there
at preprint time anyway, so the archive has a home already). Then record the
DOI/URL in `results/run_manifest.json` under a `"bulk_archive"` key and commit
that one-line change. That link is what turns "we deleted 5 GB" into "the 5 GB is
at this DOI and here are its hashes".

### 6. Laptop — pull

Git is the transfer mechanism for tiers 1 and 2; that is the whole point of
keeping them small.

```bash
git checkout release/v1.0.0 && git pull
python scripts/release_provenance.py --verify results/run_manifest.json
```

That verify re-hashes every tier-1 and tier-2 file and must print `OK`. If the
lab machine could not push (no credentials, restricted network), use the bundle
instead — it carries the same files plus the manifest, and re-verifies every hash
before writing anything:

```bash
python scripts/release_unpack.py ~/Downloads/grin-release-<run_id>.tar.gz --dry-run
python scripts/release_unpack.py ~/Downloads/grin-release-<run_id>.tar.gz
```

### When weights stay but the manifest is wrong

`--stamp-existing` versions and hashes the `.onnx` already in `web/` without
re-exporting — no checkpoint, no GPU, runs on a laptop. Use it for weights that
are staying exactly as they are but whose manifest is not honest about them:

```bash
python scripts/export_onnx.py --rt --stamp-existing \
    --version 0.1.0-ballistic --status preview --note "..."
```

It copies bytes rather than regenerating them, so "stamped" can never quietly
mean "retrained". Confirm that by comparing the sha256 before and after.

### When an artifact changes after the run manifest was built

Do **not** rebuild the manifest anywhere but the machine that holds the run:
rebuilding needs the bulk present, and doing it on a laptop replaces a record of
gigabytes of tier-3 output with a record of nothing. Amend instead — surgical,
and logged under `amendments` so the edit is visible:

```bash
python scripts/release_provenance.py --amend results/run_manifest.json --tier 1 \
    --reason "why this was necessary"
```

`--reason` is required. A provenance record that can be edited without trace is
not a provenance record.

### A note that is not an error

`--verify` may report that text files "differ only in line endings". That means
the content matches and nothing is corrupt — the manifest was written on a
machine with a different newline convention. It clears when the bundle is next
built on that machine. Weights are always compared byte-exact and never get this
treatment.

---

## Shipping the packages

Two distributables, two registries, one git tag. The tag is what makes a version
claim in the manuscript retrievable: package metadata saying `0.1.1` is not a
release, and `pip install grintools==0.1.1` has to actually resolve before the
Code availability statement can say so.

| | name | registry | status | install |
|---|---|---|---|---|
| Python | `grintools` | PyPI | name free, nothing uploaded yet | `pip install grintools` |
| R | `grin` | CRAN | not submitted | `remotes::install_github("MurraySBennett/grin", subdir = "packages/grin")` |
| research pipeline | `grin-pipeline` | **nowhere** | n/a | `pip install -e .` |

The third is the training and validation code at the repo root. It is not a
product: it carries the `Private :: Do Not Upload` classifier so PyPI refuses it,
and the name `grin` on PyPI belongs to an unrelated project.

Keep the status column honest. Every place that says `pip install grintools` or
`install.packages("grin")` is a claim that resolves or does not, and a reader who
finds it does not stops trusting the rest.

### 0. One-time account setup (before the first release only)

Trusted publishing means no API token exists to leak, be rotated, or be committed
by accident. It needs a *pending publisher* on each registry, which reserves the
name and requires no prior upload — so there is never a step where a token has to
exist, not even the first time.

On **pypi.org** → Account settings → Publishing, and again on **test.pypi.org**
(separate account, separate project namespace, no shared credentials):

| field | PyPI | TestPyPI |
|---|---|---|
| PyPI project name | `grintools` | `grintools` |
| Owner | `MurraySBennett` | `MurraySBennett` |
| Repository name | `grin` | `grin` |
| Workflow name | `publish.yml` | `publish-testpypi.yml` |
| Environment name | `pypi` | `testpypi` |

The two workflows declare those environments, and GitHub creates them on first
run. Set them on the registry side too: an environment is the only place a
required reviewer can be attached, which is what makes an accidental tag survivable.

### 1. TestPyPI dry run

Do this **before** tagging anything. A PyPI version number can never be reused,
even after deleting the file, so the first time the build, the metadata, the OIDC
handshake and the post-install smoke test run together, they should run somewhere
a mistake costs nothing.

Actions tab → **publish (TestPyPI dry run)** → Run workflow. Leave `dev_suffix`
empty for the real version. It builds, re-verifies the weights and the parity
artefact, uploads over OIDC, then reinstalls *from the index* on Python 3.9 and
3.13 and runs the packaged smoke test. Green means the real release is mechanical.

Re-running on an unchanged version uploads nothing (TestPyPI refuses duplicates),
so for a genuinely fresh attempt pass `dev_suffix` = `.dev2`. That tests the
pipeline rather than the exact bytes you will release — so make the last dry run
before tagging a no-suffix one.

### 2. Verify before tagging

Both must be green **before** the tag, because the tag is what CI publishes from.

```bash
# Python: build, check metadata, install the wheel, test from OUTSIDE the repo
python -m build packages/grintools
twine check --strict packages/grintools/dist/*
pip install --force-reinstall packages/grintools/dist/*.whl
mkdir -p /tmp/grin_smoke && cp packages/grintools/tests/test_*.py /tmp/grin_smoke/
(cd /tmp/grin_smoke && pytest -q)     # must be green from a directory with no source

# The weights the version is about to pin, and the cross-language agreement the
# manuscript claims. Both are cheap and neither needs a GPU.
pytest tests/test_runtime_parity.py tests/test_parity_reference.py -v
python tests/gen_parity_reference.py --check     # artefact current with the model

# R: check as CRAN does, with libtorch ABSENT (that is CRAN's environment)
R CMD build packages/grin
R CMD check --as-cran grin_*.tar.gz
```

Running the R check outside the repo matters for the same reason the Python one
does: a `grintools/` directory in the working directory shadows the installed
package through implicit namespace resolution, so a test can pass against source
that was never packaged.

On a machine with no libtorch — the laptop — the R half of the parity test
**skips**, and a skip reads exactly like a pass in a terminal. Close most of that
gap locally with:

```bash
python scripts/verify_parity_without_libtorch.py
```

It runs the R package's own TorchScript graph through Python's torch and feeds the
result to R's own post-graph functions, so the layer written twice — intervals,
recalibration scaling, construct probabilities, `decision_*` — is genuinely
checked. It prints what it did not cover (`grin_infer()`'s tensor plumbing), which
only the `r-package` CI job can reach.

### 3. Tag and release

The tag must match `packages/grintools/pyproject.toml`'s version exactly, without
the `v`; `publish.yml` refuses the release otherwise, because a release tagged
`v0.1.0` that ships `0.1.1` makes every version claim in the paper false and
nothing downstream can detect it.

```bash
git tag -a v0.1.1 -m "GRIN 0.1.1 — first PyPI release"
git push --tags
gh release create v0.1.1 --title "GRIN 0.1.1" --notes-file packages/grin/NEWS.md
```

Publishing the GitHub release fires `.github/workflows/publish.yml`. It builds the
sdist and wheel, checks the tag against the package version, re-verifies the
bundled weights against their provenance sidecar and the parity artefact against
those weights, runs `twine check --strict`, installs the wheel and runs the
packaged smoke test from outside the repo — and only then mints the OIDC
credential and uploads. A final job installs `grintools==<tag>` from PyPI and runs
the smoke test again, because a release that cannot be installed from the index is
not a release.

### 4. What becomes true on publication

Same discipline as the CRAN list below: do not write these before the upload
succeeds. The difference is that PyPI is same-day, so the window is minutes, not
weeks — but a site that says `pip install grintools` while the index 404s is the
same class of false claim either way. Deploy the site **after** the release
publishes, not before.

**Done for 0.1.1 on 2026-12-04**, after `publish.yml` went green and
`pip install grintools==0.1.1` resolved from the index in a clean environment:

* `web/tutorial-install.html` — the "Where things stand" card now says Python is
  on PyPI and only R is pending CRAN; the Python block is `pip install
  "grintools[plot]"` with the git route demoted to a one-line development-version
  note. The card also carries the version-pins-the-weights point, which is what
  makes a citation reproducible.
* `packages/grintools/README.md` and the repo `README.md` were already written for
  the released state and needed no second edit.

Still open:

* The manuscript's Code availability statement can now name
  `pip install grintools==0.1.1` rather than a commit hash.
* CRAN is untouched — see step 6. Every "not yet on CRAN" on the site and in the
  READMEs is still true and must stay until the acceptance email.

For the next release, the only one of these that recurs is the version number in
the Code availability statement; the site copy is already in its released shape.

### 5. Archive for a citable DOI

Enable the repo in Zenodo **before** cutting the release — Zenodo only sees
releases created after the hook is switched on. The release then mints a DOI;
record it in `CITATION.cff` under `doi:` and in the manuscript.

This is a *software* DOI and is not the same thing as the OSF bulk-artifact DOI
already in `results/run_manifest.json` under `bulk_archive`. The paper needs both:
one identifies the code, the other the gigabytes of training output the figures
rest on.

### 6. CRAN

CRAN is a human queue, and unlike PyPI it is not same-day. Submit via
<https://cran.r-project.org/submit.html> with `packages/grin/cran-comments.md`.

The one thing that will draw a comment is libtorch. The `torch` package downloads
it on first *use*, not at install, so it is absent on CRAN's check machines and
the package must degrade cleanly rather than fail:

* examples that infer are `\donttest{}` **and** guarded by
  `if (torch::torch_is_installed())`
* the vignette sets `eval` from `torch::torch_is_installed()` and prints a note
  when output is omitted
* inference tests `skip_if_not(torch::torch_is_installed())`

`cran-comments.md` states all three up front. Re-run `R CMD check --as-cran` with
libtorch genuinely absent before every resubmission — that, not a local run with
libtorch present, is the check CRAN actually performs.

On acceptance, three things become true that are currently written as pending:

* add `https://cran.r-project.org/package=grin` to `CITATION.cff` `identifiers`
* replace the "from GitHub until this is on CRAN" install block in
  `packages/grin/README.md` with `install.packages("grin")`
* the manuscript's Code availability statement can name CRAN rather than a commit

Do not write any of them before the acceptance email arrives. A README promising
`install.packages("grin")` while CRAN is still reviewing is the same class of
false claim this whole section exists to remove.

---

## Shipping the website

```bash
# laptop
python scripts/release_provenance.py --verify results/run_manifest.json    # must be OK
git checkout main && git merge --no-ff release/v1.0.0 && git push
```

The push triggers `.github/workflows/deploy.yaml`. Its smoke check runs **before**
any upload and will refuse to deploy if: a manifest names a file not in the
commit, a sha256 disagrees with its file, `provenance_status` is still
`unverified_legacy_checkpoint`, the version is still `0.0.0-preview-*`, the
`.onnx` filename is unversioned, or a tier-1 artifact disagrees with
`results/run_manifest.json`.

Then confirm what the CDN actually serves — a green workflow proves the upload
succeeded, not that a visitor gets the new model:

```bash
python scripts/verify_deploy.py
```

It fetches the live manifest and the live `.onnx`, cache-busted, and hashes the
served bytes against this working tree. Exit 0 means the site is genuinely
current. If it fails right after a green run, wait a minute and retry — the
CloudFront invalidation is asynchronous.

**Sanity check in a real browser afterwards:** open the analyse page in a private
window, run one example, and confirm the numbers are plausible. The hash checks
prove the right bytes shipped; they do not prove the model is good.

---

## Is the manuscript safe to finalise?

Work through this before submitting. Each line is checkable from the laptop.

- [ ] `python scripts/release_provenance.py --verify results/run_manifest.json` prints OK.
- [ ] `results/run_manifest.json` records a **clean** tree (`git.dirty` is `false`).
      A dirty release means the recorded commit is not the code that ran.
- [ ] `results/validation/SUMMARY.md` has **no FAIL rows**. As of the last commit
      it had two: `v05` (speed) and `v11` (amortized comparison) were both in
      `ERROR`. Confirm the new run cleared them, or that the manuscript does not
      rest on them.
- [ ] Every figure in the paper has its backing CSV in `results/manuscript/`, and
      the figure can be redrawn on the laptop from that CSV alone.
- [ ] Every `\pending{}` in the manuscript is resolved against a number that
      exists in a tracked tier-2 file.
- [ ] `git.commit` in the run manifest is an ancestor of what you tag. Tag it:
      `git tag -a v1.0.0 -m "manuscript submission" && git push --tags`
- [ ] The bulk archive is uploaded and its DOI recorded in the run manifest.
- [ ] `CITATION.cff` version and `setup.py` version match the release (both were
      `0.1.0`).

### The RT model's status — decided

Export `cmrt` with **`--status preview`**, not `--status release`.

This is not a judgement call at the moment. `docs/dynamic_grt_rt_design.md` §0
records the gate evidence: gates 1, 3 and 4 are satisfied, gate 2 misses its
stated threshold in the near-zero-drift condition (confirmed at n = 2,000,000, so
it is a real miss rather than Monte Carlo noise), and **gates 5–8 have not been
run at all**. No dynamic-GRT network has ever been trained — there is no training
script for it yet.

So the `cmrt` weights on the site are, and will remain until that work is done,
the **retired ballistic model**. §6 of the design doc forbids using it or its
84.6% five-way architecture result as evidence for the replacement, and the
standing instruction is that the manuscript's RT section stays out of the
submission until the gates pass. Nothing found so far changes that.

Concretely, for this release:

- `python scripts/export_onnx.py --rt --install --version 1.0.0 --status preview`
  (CI permits `preview` and prints a note; it refuses the legacy placeholders).
- Keep the site's RT model labelled experimental.
- Keep the RT section out of the submission.
- Do not cite `SUMMARY.md` rows `v14`–`v16` as evidence for the replacement —
  `v14` is literally "architecture recovery (5-way SFT)", a regression check on
  the retired five-way model.

Shipping `cmrt` marked `release` while its numbers still come from the retired
generator is the one failure mode here that no hash check can catch, which is why
this is written down rather than left to be re-derived.
