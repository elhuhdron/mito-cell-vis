import pytest

from mito_cell_vis.paths import ProtectedPathError, check_output_path, new_output_dir


def test_inputs_are_refused():
    with pytest.raises(ProtectedPathError):
        check_output_path("/data/inputs/Retina_macaque_MEA_REIMAGE-ufine-dev/x")


def test_new_output_dir_name():
    p = new_output_dir("2099-01-01", "pytest-name-check")
    assert p.name == "2099-01-01-mcv-pytest-name-check" and not p.exists()
