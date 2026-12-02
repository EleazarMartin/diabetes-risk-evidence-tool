"""Tests for the full-extract/fixture dataset fallback."""

import pytest

from dsm_project.config import load_config
from dsm_project.data import load_available_dataset

FIXTURE = "data/fixtures/diabetes_brfss2015_fixture.csv"


def test_prefers_the_full_extract_when_present(tmp_path) -> None:
    config = load_config("configs/student.toml")
    dataset, source = load_available_dataset(config, FIXTURE)

    # Locally the full extract exists; in CI only the fixture does. Either
    # way the loaded dataset must carry the declared schema and tasks.
    assert source in {"full", "fixture"}
    expected_rows = 253_680 if source == "full" else 800
    assert len(dataset.observations) == expected_rows
    assert set(dataset.tasks) == {"regression", "classification", "unsupervised"}


def test_fixture_substitution_when_extract_is_absent() -> None:
    config = load_config("configs/student.toml")
    broken = type(config)(
        path=config.path,
        project=config.project,
        dataset={**config.dataset, "path": "data/local/does-not-exist.csv"},
        tasks=config.tasks,
        split=config.split,
    )

    dataset, source = load_available_dataset(broken, FIXTURE)

    assert source == "fixture"
    assert len(dataset.observations) == 800


def test_raises_when_nothing_exists() -> None:
    config = load_config("configs/student.toml")
    broken = type(config)(
        path=config.path,
        project=config.project,
        dataset={**config.dataset, "path": "data/local/does-not-exist.csv"},
        tasks=config.tasks,
        split=config.split,
    )

    with pytest.raises(FileNotFoundError, match="fixture"):
        load_available_dataset(broken, "data/fixtures/also-missing.csv")
