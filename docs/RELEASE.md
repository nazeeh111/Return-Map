# Rebuild and verify a release

Use a clean Git checkout of the revision in `replay-checks.json`. The publisher uses the packaging backend declared in `pyproject.toml`. Install Python 3.10 or newer, a compatible NumPy and OpenCV, pytest, a Python build frontend and Node 22 or newer for the JavaScript tests. The optional external comparisons are described in [the benchmark guide](BENCHMARKS.md).

## Check a downloaded release

Download every named asset to a new directory, excluding GitHub's automatic source archives. From the matching source checkout run the following. The `gh` command needs an authenticated GitHub CLI with read access.

```sh
gh release download v0.1.0 --repo nazeeh111/Return-Map --dir work/download
(cd work/download && shasum -a 256 -c SHA256SUMS)
python -m pip install work/download/*.whl
python scripts/release.py verify work/download
```

Compare the tag and recorded commit with the public repository. Checksums identify changes to the files. A checksum file served beside the assets cannot independently authenticate their publisher. Only open trusted maps and locally built comparison libraries.

## Build locally

Use fresh work and output directories. A build must use the committed results for its revision. The verifier checks both archives byte-for-byte against the reviewed project files. It also checks the embedded viewer, the station map, the reported challenge outcomes, the paired image package and the HTML report against its aggregate data.

```sh
python -m pip install build pytest
python -m build
python -m pip install dist/*.whl
python scripts/audit.py dist/*.whl dist/*.tar.gz
python -m pytest
python scripts/study.py --verify docs/results.json
python scripts/release.py demo work/example
node tests/viewer.cjs work/example/demo/station.html
python scripts/release.py assemble work/example/demo dist work/assets
node tests/report.cjs work/assets/results.html
python scripts/release.py verify work/assets
```

The optional SPZ integration test is skipped unless you add `--spz-lib PATH` and explicitly name the `tests` directory. The JavaScript tests check the software rasterizer and control behavior with a canvas sink. They do not test a browser's layout. The procedural demo must pass for both registered depth and stereo, including the decoy and a cold restart. The test that kills a writer uses a disposable database.

The release utility performs local checks only. It excludes build environments, private work directories, system binaries, third-party comparison implementations, the ORB vocabulary, original journey recordings, traces, physical maps and model weights. The only images and map in the example package come from the procedural station generator. See the [distribution inventory](../NOTICE.md). No benchmark results are fetched at install time.
