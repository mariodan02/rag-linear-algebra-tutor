# data/raw

This folder is empty in the public repository. The sources live here, but they
are not included. Put them here with the exact names below; `make manifest` then
checks each file against the SHA-256 recorded in [`../MANIFEST.md`](../MANIFEST.md).

## Benchmarks (not included)

| File | Dataset | Hub revision | Licence |
|---|---|---|---|
| `umath_algebra_test.csv` | [`toloka/u-math`](https://huggingface.co/datasets/toloka/u-math), split `test`, subject `algebra` (180 items) | `7210f97b3f21122c3a90126935e966ca7d8951b6` | see the dataset card |
| `ugmath_linear_algebra_test.csv` | [`UGMathBench/ugmathbench`](https://huggingface.co/datasets/UGMathBench/ugmathbench), config `Linear_algebra`, split `test` (498 items) | `8ab16f0c131a9b3b52195e64175cb5a8f3881bbf` | GPL-3.0 |

To download them:

```bash
.venv/bin/pip install -e ".[data]"
python scripts/prepare_datasets.py --data-dir data --force
make manifest
```

The script downloads the current version from the Hub. If `make manifest`
reports a different digest, the dataset has changed upstream since the thesis
runs. The reference is the revision in the table above.

## Course textbooks (not included)

```
algebra-lineare-2ndEditionVF.tex    theory: Albano, D'Apice, Salerno, CUES 2002
LibroEse2011_ISBNCorretto_VF.tex    exercises: Albano, CUES 2011
```

The rights to these books rest with the course's teaching staff, and they are
not distributed.

Tests that need any of these files are skipped when the file is missing. Run
`pytest -rs` to see why each one was skipped.
