"""Fixtures shared by the database tests."""

import pytest

from e2e_devkit.database.audits.connection import init_audits


@pytest.fixture
def store(tmp_path):
    """:return: the path of a freshly initialised store."""
    return init_audits(tmp_path / "metadata" / "audits.sqlite")
