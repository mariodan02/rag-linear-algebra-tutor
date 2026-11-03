"""The other open models on the cluster, each on a node of its own, while their job runs.

`webapp/hpc/serve_generator.sbatch` serves Qwen3 235B or Llama 3.3 70B on a GPU
node, as the second node of RQ5's two-node job did, and leaves where it listens
and its key in `<dir>/<name>/`, 600 files that vanish when the job ends. The
solver reads them at every question: a model is offered while its files are
there, and a job that ended takes its model off the page by itself.

**The models are RQ5's.** Ids and revisions are those the RQ5 runs recorded
(`rq5_small_open_no_retrieval/0926ad70bc8c`, `rq5_qwen3_no_retrieval/4415fe6705a2`),
and so are the timeout and the retries; `tests/test_cluster_models.py` holds this
table equal to the job's. The judge stays Nemotron, as in RQ5 (D111).
"""

from __future__ import annotations

from pathlib import Path

from linalg_rag.types import FrozenModel
from linalg_solver.providers import SessionKeyBackend

__all__ = ["CLUSTER_MODELS", "GENERATORS_ENV", "ClusterModel", "offered"]

GENERATORS_ENV = "LINALG_SOLVER_GENERATORS_DIR"


class ClusterModel(FrozenModel):
    name: str
    model_id: str
    model_version: str


#: What `serve_generator.sbatch` can serve, by the name its MODEL takes.
CLUSTER_MODELS: dict[str, ClusterModel] = {
    "qwen3": ClusterModel(
        name="qwen3",
        model_id="Qwen/Qwen3-235B-A22B-Instruct-2507-FP8",
        model_version="e156cb4efae43fbee1a1ab073f946a1377e6b969",
    ),
    "llama": ClusterModel(
        name="llama",
        model_id="meta-llama/Llama-3.3-70B-Instruct",
        model_version="6f6073b423013f6a7d4d9f39144961bfbfbc386b",
    ),
}


def _read(path: Path) -> str | None:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return text or None


def offered(directory: Path | None) -> dict[str, bool]:
    """Every model the job can serve, and whether its job is serving it now."""
    return {
        name: directory is not None
        and _read(directory / name / "node") is not None
        and _read(directory / name / "key") is not None
        for name in CLUSTER_MODELS
    }


def backend(directory: Path, name: str) -> SessionKeyBackend | None:
    """The backend for one question to `name`, or `None` when its job is not running."""
    model = CLUSTER_MODELS.get(name)
    if model is None:
        return None
    node, key = _read(directory / name / "node"), _read(directory / name / "key")
    if node is None or key is None:
        return None
    return SessionKeyBackend(
        key=key,
        base_url=f"http://{node}/v1",
        model_id=model.model_id,
        model_version=model.model_version,
        timeout_s=600.0,
        retries=3,
        # The variable RQ5 declared for this generator's key: the provenance
        # names the kind of key, never its value.
        api_key_env="RQ5_GENERATOR_API_KEY",
    )
