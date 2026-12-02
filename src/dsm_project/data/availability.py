"""Choose between the full local extract and the committed CI fixture.

The full BRFSS extract lives in git-ignored ``data/local/`` and therefore
does not exist on a fresh clone or in continuous integration. The committed
stratified fixture preserves the schema and both target classes, so every
notebook can execute anywhere; scientific conclusions are stated from the
full extract and clearly labeled as such.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from dsm_project.config import ProjectConfig
from dsm_project.contracts import ProjectDataset
from dsm_project.data.registry import load_project_dataset


def load_available_dataset(
    config: ProjectConfig,
    fixture_path: str | Path,
) -> tuple[ProjectDataset, str]:
    """Load the configured dataset, falling back to the committed fixture.

    Parameters
    ----------
    config
        Project configuration whose ``dataset.path`` names the full,
        git-ignored extract.
    fixture_path
        Repository-relative path of the committed CI-safe fixture that
        shares the full extract's schema.

    Returns
    -------
    tuple[ProjectDataset, str]
        The loaded dataset and its source label: ``"full"`` when the
        configured extract was found, else ``"fixture"``.

    Raises
    ------
    FileNotFoundError
        If neither the configured extract nor the fixture exists.
    """

    configured = config.root / Path(str(config.dataset.get("path", "")))
    if configured.is_file():
        return load_project_dataset(config), "full"

    fixture = config.root / Path(fixture_path)
    if not fixture.is_file():
        raise FileNotFoundError(
            f"Neither {configured} nor fixture {fixture} exists"
        )
    substituted = replace(
        config,
        dataset={**config.dataset, "path": str(Path(fixture_path))},
    )
    return load_project_dataset(substituted), "fixture"
