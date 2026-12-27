"""The command line: what it accepts, and what it says when something is wrong."""
import pytest

from planetary_stacker import __main__ as main
from planetary_stacker import cli
from planetary_stacker.model import FinishSettings, StackSettings


def test_help_names_every_command(capsys):
    with pytest.raises(SystemExit) as e:
        main.main(["--help"])
    text = capsys.readouterr().out
    assert e.value.code == 0
    assert all(name in text for name in cli.COMMANDS)


@pytest.mark.parametrize("name", list(cli.COMMANDS))
def test_every_command_has_help(name, capsys):
    with pytest.raises(SystemExit) as e:
        main.main([name, "--help"])
    assert e.value.code == 0 and "usage:" in capsys.readouterr().out


def test_settings_from_text():
    s = cli._changed(FinishSettings(),
                     ["strength=0.3", "auto=false", "method=richardson-lucy", "gamma=none", "balance=[1,1.1,1.2]"])
    assert (s.strength, s.auto, s.method, s.gamma, s.balance) == (0.3, False, "richardson-lucy", None, [1, 1.1, 1.2])
    with pytest.raises(cli.Problem, match="NAME=VALUE"):
        cli._changed(StackSettings(), ["percnt=3"])


def test_a_missing_file_is_said_plainly(capsys, tmp_path):
    assert main.main(["stack", str(tmp_path / "gone.ser")]) == 1
    assert "There is no file" in capsys.readouterr().err


def test_an_empty_folder_is_said_plainly(capsys, tmp_path):
    assert main.main(["stack", str(tmp_path)]) == 1
    assert "No recordings" in capsys.readouterr().err


def test_a_path_opens_the_window(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(main, "_window", lambda paths, smoke=False: seen.append((paths, smoke)) or 0)
    assert main.main([]) == 0 and main.main([str(tmp_path)]) == 0 and main.main(["--smoke-test"]) == 0
    assert seen == [([], False), ([str(tmp_path)], False), ([], True)]


def test_progress_in_a_log_is_ten_lines(capsys):
    p = cli.Progress("x")
    for k in range(1001):
        p(k / 1000, "Stacking")
    assert len(capsys.readouterr().err.splitlines()) == 11
