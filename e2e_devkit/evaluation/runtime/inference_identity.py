"""Content and policy identity for model-owned integrations."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from e2e_devkit.common.artifact_io import directory_sha256, file_sha256, json_value
from e2e_devkit.common.validation import require_int, require_text


def inference_identity(
    driver: Mapping[str, Any], *, source: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Record explicit model policy without importing or initializing its runtime.

    A factory spec may declare identity.artifacts (name -> checkpoint file or directory),
    model_revision, preprocessing and sampling (seed/policy). Undeclared values
    remain unknown. Paths alone never stand in for checkpoint content identity. The
    sampling seed is recorded, never propagated: the model owns its sampler and
    receives its seed through its own factory arguments.
    """
    declared = driver.get("identity", {})
    if not isinstance(declared, Mapping):
        raise TypeError("driver identity must be a mapping")
    artifacts = declared.get("artifacts", {})
    if not isinstance(artifacts, Mapping):
        raise TypeError("identity artifacts must map names to files or directories")
    artifacts = dict(artifacts)
    sampling = declared.get("sampling")
    if sampling is not None:
        if not isinstance(sampling, Mapping):
            raise TypeError("sampling identity must contain seed and policy")
        require_int(sampling.get("seed"), "sampling seed", minimum=0)
        require_text(sampling.get("policy"), "sampling policy")
    revision = declared.get("model_revision")
    if revision is not None:
        require_text(revision, "model revision")
    return json_value(
        {
            "driver": {
                key: value for key, value in driver.items() if key not in {"identity", "controller"}
            },
            "model_revision": revision,
            "artifacts": {
                require_text(name, "artifact name"): {
                    "sha256": (directory_sha256 if Path(path).is_dir() else file_sha256)(path)
                }
                for name, path in artifacts.items()
            },
            "preprocessing": declared.get("preprocessing"),
            "sampling": sampling,
            "source": source,
        },
        what="inference identity",
        require_finite=True,
    )
