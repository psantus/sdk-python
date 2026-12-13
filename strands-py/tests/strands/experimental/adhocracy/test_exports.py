"""Tests for lazy experimental Adhocracy exports."""

import strands.experimental as experimental


def test_experimental_package_lazy_loads_adhocracy() -> None:
    module = experimental.adhocracy

    assert module.Adhocracy.__name__ == "Adhocracy"
    assert "adhocracy" in experimental.__all__
