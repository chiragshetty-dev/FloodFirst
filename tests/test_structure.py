"""Project structure, dependency, and startup verification tests."""

import importlib

import main


def test_required_dependencies_available() -> None:
    """Verify all required third-party libraries can be imported."""
    for pkg in ("numpy", "pygame", "matplotlib", "pytest"):
        module = importlib.import_module(pkg)
        assert module is not None


def test_all_project_modules_importable_without_circular_imports() -> None:
    """Verify every FloodFirst module imports cleanly."""
    modules = (
        "config",
        "world",
        "drone",
        "camera",
        "belief",
        "planners",
        "simulate",
        "view",
        "experiments",
        "main",
    )
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_startup_prints_expected_message(capsys) -> None:
    """Verify startup prints the expected initialization message without opening Pygame."""
    exit_code = main.main()
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "FloodFirst initialized successfully." in captured.out
