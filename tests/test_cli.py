"""The command line: things that are not covered by a phase's own tests."""

import subprocess
import sys
import threading
import time

from taskmaster import cli


def test_exit_waits_for_the_windows_thread_to_finish():
    finished = []
    thread = threading.Thread(target=lambda: (time.sleep(0.3), finished.append(True)))
    thread.start()
    cli.wait_for_window({thread}, status=0)
    assert finished == [True]


def test_exit_does_not_hang_on_a_stuck_window():
    program = (
        "import threading, time; from taskmaster import cli\n"
        "t = threading.Thread(target=time.sleep, args=(60,)); t.start()\n"
        "print('work done'); cli.wait_for_window({t}, status=0)"
    )
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=40, check=False
    )
    assert done.returncode == 0 and "work done" in done.stdout


def test_run_without_a_goal_explains_what_to_do(tmp_path, capsys):
    assert cli.main(["run", "--goal", str(tmp_path / "none.json")]) == 1
    assert "Teach one first" in capsys.readouterr().out


def test_stopping_in_the_middle_of_a_question_is_clean(monkeypatch, capsys, tmp_path):
    def nobody_there(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", nobody_there)
    goal = tmp_path / "goal.json"
    args = ["teach", "--simulate", "left_of", "--seed", "3", "--interactive", "--goal", str(goal)]
    assert cli.main(args) == 130
    assert "Stopped" in capsys.readouterr().out
    assert not goal.exists()
