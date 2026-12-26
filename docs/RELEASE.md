# Rebuild and verify a release

Use a clean Git checkout of the revision in `replay-checks.json`. The publisher uses the [uv build backend](https://docs.astral.sh/uv/concepts/build-backend/) declared in `pyproject.toml`. Install Python 3.10 or newer, a compatible NumPy and OpenCV, pytest, a Python build frontend and Node 22 or newer for the JavaScript tests. The optional external comparisons are described in [the benchmark guide](BENCHMARKS.md).

## What to open

| Asset | Use |
| --- | --- |
| `station.html` and `station-stereo.html` | Offline 3D inspectors. Start at the final return. Use Next loss to see the dropout and the lookalike |
| `station.rmap` and `station-stereo.rmap` | Portable maps from those two replays. Make a copy before editing |
| `station-pairs.zip` and `replay-checks.json` | Generated input pairs, calibration, commands and observed outcomes |
| `results.html` and `results.json` | Interactive recorded comparisons and the same measurements for analysis |
| Wheel and source archive | Python package and source distribution |
| `LICENSE`, `NOTICE.md` and `SHA256SUMS` | Terms, dependency inventory and release file hashes |

## Check a downloaded release

Download every named asset to a new directory, excluding GitHub's automatic source archives. From the matching source checkout run the following. The `gh` command needs an authenticated GitHub CLI with read access.

```sh
gh release download v0.1.0 --repo nazeeh111/Return-Map --dir work/download
(cd work/download && shasum -a 256 -c SHA256SUMS)
python -m pip install work/download/*.whl
return-map --version
python scripts/release.py verify work/download
```

Compare the tag and recorded commit with the public repository. Checksums identify changes to the files. A checksum file served beside the assets cannot independently authenticate their publisher. Only open trusted maps and locally built comparison libraries.

## Build locally

Use fresh work and output directories. A build must use the committed results for its revision. The verifier checks both archives byte-for-byte against the reviewed project files. It also checks the embedded viewer, the station map, the reported challenge outcomes, the paired image package and the HTML report against its aggregate data.

```sh
python -m pip install uv==0.11.20 pytest
uv build --offline --no-python-downloads
python -m pip install dist/*.whl
python scripts/audit.py dist/*.whl dist/*.tar.gz
python -m pytest
python scripts/study.py --verify docs/results.json
python scripts/release.py demo work/example
node tests/viewer.cjs work/example/demo/station.html
node tests/viewer.cjs work/example/demo/station-stereo.html
python scripts/release.py assemble work/example/demo dist work/assets
node tests/report.cjs work/assets/results.html
python scripts/release.py verify work/assets
```

The archive audit checks the CLI entry point, dependency and license declarations, package name, version, wheel tag, source description and every entry in the wheel's `RECORD`. It expects uv 0.11 metadata version 2.4 or 2.5. The publisher used uv 0.11.20, which includes its own backend and can build the archives offline. Installing the wheel still requires NumPy and OpenCV. The station verifier checks acquisition times, calibration and a SHA-256 digest over all decoded observation fingerprints for each sensor. It compares all 98 sensor pairs with the corresponding receipts in the two exported maps. The example pins come from the seed-21 generator using NumPy 2.5.2 and OpenCV 4.12.0 on little-endian arm64. A different drawing implementation can produce different pixels. Verify the downloaded pairs before regenerating them.

Release verification also requires the shared-frame trajectory comparison for every multi-method journey. Collect the full study with the eight reference paths described in the [benchmark guide](BENCHMARKS.md#rebuild-the-collection).

The optional SPZ integration test is skipped unless you add `--spz-lib PATH` and explicitly name the `tests` directory. The JavaScript tests check the software rasterizer and control behavior with a canvas sink. They do not test a browser's layout. The procedural demo must pass for both registered depth and stereo, including the decoy and a cold restart. The test that kills a writer uses a disposable database.

The release utility performs local checks only. It excludes build environments, private work directories, system binaries, third-party comparison implementations, the ORB vocabulary, original journey recordings, traces, physical maps and model weights. The only images and map in the example package come from the procedural station generator. See the [distribution inventory](../NOTICE.md). No benchmark results are fetched at install time.
