# Return Map

Stream registered RGB-D or rectified stereo into a 3D map, evict detailed pages from RAM, and check whether the camera has returned. The engine runs locally on a CPU. The offline viewer shows the camera path, measured surfaces and gaps, rejected matches, queue pressure and corrections.

![The measured camera path through a generated station. A proposed match with 88 inliers fails the depth check. The next observation recovers page one.](docs/station.png)

*The generated station challenge. On frame 48 the camera sees a similar concourse with different geometry. A frame later it finds the original kiosk.*

Return Map began as SceneMemory. This is a research implementation for recorded input. It can lose tracking, accept a wrong place, and accumulate drift. It does not guarantee a deadline, a process memory ceiling, or safe navigation.

[Run the example](#try-an-eviction-and-return) · [Import a recording](#bring-a-recording) · [Measured results](docs/RESULTS.md) · [Check a release](docs/RELEASE.md)

On the two primary recordings, guided search recovered **177 of 185** withheld views with 64 anchors per page. The first pass alone recovered 136 on the same maps. The wider search costs time and accepted a wrong later pose on KITTI 09. **No 10 Hz journey finished** on the evaluation host. See the [evidence and limits](docs/RESULTS.md#what-a-second-search-buys).

## Try an eviction and return

Use Python 3.10 or later. From the repository root, install into a fresh environment. The commands below use a POSIX shell.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install .
return-map demo station.rmap --html station.html
return-map check station.rmap
return-map inspect station.rmap --summary
```

Open `station.html` locally. Switch to **Memory** and click **Next eviction**. The displaced page turns grey. Toggle **RAM only** to watch it disappear. Use **Next loss** twice to inspect the depth dropout and the lookalike. Expand **Pose and match evidence** to see why the lookalike failed. Select **Next return** to find the reloaded page. The point cloud shows final corrected geometry. Scrubbing selects the historical pose and its input coverage. Blank regions have no displayed measurement. Use the coverage mask to tell a sensor gap from preview subsampling.

The demo generates a station walk, limits the cache to two pages, and asks for a match after leaving the kiosk behind. A passing run must evict the starting page, withhold a pose at the lookalike, recover the original page from a different viewpoint and locate it again after closing the writer. It exits nonzero if a check fails. It uses no downloaded scenes. Add `--stereo` to exercise a rectified pair and a lookalike with different disparity.

For a loop with a page-attached note, run `python examples/loop.py loop-example` and open `loop-example/loop.html`. The example checks that the note followed the measured surface after correction and restart.

## Bring a recording

```sh
return-map record-demo pairs --stereo --challenge
return-map replay pairs/journey.jsonl stereo.rmap --log timings.jsonl --render-every 6
return-map locate stereo.rmap pairs/journey.jsonl --start 47 --limit 2 --guided --render return.png
return-map export stereo.rmap stereo.html
return-map export stereo.rmap route.csv
return-map export stereo.rmap geometry.ply
return-map export stereo.rmap portable.rmap
```

The query starts at the lookalike and checks at most two inputs. Only a verified place can create `return.png`. Its alpha channel is zero at unmeasured pixels. The command reads the selected page without adding the query to the map. Add `--context` to fill some gaps from directly connected measured pages. New pixels have lower confidence. Original measurements stay intact. For an array-based query, use [locate_and_render](docs/INPUTS.md#read-only-camera-view).

Use `return-map replay PATH MAP` with a KITTI greyscale sequence, TUM RGB-D folder, Stanford Lounge, Redwood Bedroom, Karlsruhe drive or a [calibrated image manifest](docs/INPUTS.md). Without `--hz` the importer processes all selected frames sequentially. Add `--hz 10` for a fixed-rate test with a finite queue and counted drops. For long imports use `--resume` with the same recording. Use `--segment` when a new clock and lost motion prior are intentional. Output paths must be new.

## Live API

```python
from returnmap import Live, frames

with Live("stream.rmap") as engine:
    for frame in frames("pairs/journey.jsonl"):
        receipt = engine.submit(frame)
        if receipt is None:
            print("Queue full", engine.dropped)
        else:
            print(receipt.result()["status"])
```

Call `engine.stats()` for queue occupancy and measured peak sensor bytes. The example waits on every result. [Asynchronous ingestion](examples/live.py) keeps a bounded list of futures and checks for drops. Producers can supply `Frame` objects directly. `Mapper.process` is the synchronous entry point.

## How it works

* The tracker uses optical flow, ORB anchors and robust metric PnP. A separate depth grid checks candidate geometry. Ambiguity and contradictory range evidence can prevent a return.
* Each page stores isotropic Gaussian samples at two scales in local coordinates. Sparse observations can survive eviction of detailed appearance. A verified loop can update pose rows, including intervening pages, without reading their geometry. Notes and trajectory entries use the same transforms.
* SQLite commits each observation and receipt together. A retry of the last identical observation returns that receipt. A conflicting observation at the same time is rejected.
* [Resource accounting and failure modes](docs/ENGINE.md) explain working reservations, peak resident memory, pressure levels, persistence and the limits of the display.

## Evaluation and development

[Read the recorded results and limits](docs/RESULTS.md) for the equal-cost anchor comparison, cold camera queries, repeated driving trial and missed deadlines. Open `results.html` from the release package or build it locally to inspect each method and recording.

[Evaluation protocol](docs/PROTOCOL.md) · [Reproduction and reference systems](docs/BENCHMARKS.md) · [Distribution and licenses](NOTICE.md)

```sh
python -m pip install -e '.[test]'
python -m pytest
node --test tests/viewer.cjs
mkdir -p work
python scripts/report.py docs/results.json work/results.html
node tests/report.cjs work/results.html
python scripts/audit.py
```

Use Node 22 or later for the standalone renderer tests. No Node runtime is needed to use the offline HTML. For an issue, include the version, calibration, input dimensions, policy and a small shareable reproducer. Keep private maps, descriptors and sensor traces out of public issues.

## License

The original engine and viewer are MIT licensed. The offline viewer includes Public Sans under SIL OFL 1.1. External recordings, mapping systems, pretrained weights and their third-party rasterizers are excluded. See [NOTICE.md](NOTICE.md).
