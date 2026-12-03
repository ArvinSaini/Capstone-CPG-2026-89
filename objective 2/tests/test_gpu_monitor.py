"""Tests for gpu_monitor.sh (run under bash)."""
import os
import re
import shutil
import subprocess
import sys
import time

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONITOR = os.path.join(HERE, "utils", "gpu_monitor.sh")
UTC = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")


def _bash():
    """A POSIX bash: Git's on Windows (System32\\bash.exe is WSL), else PATH."""
    if sys.platform == "win32":
        git = shutil.which("git")
        if git:
            root = os.path.dirname(os.path.dirname(git))          # .../Git/mingw64 -> .../Git
            for rel in (("usr", "bin", "bash.exe"), ("bin", "bash.exe")):
                p = os.path.join(os.path.dirname(root), *rel)
                if os.path.exists(p):
                    return p
    found = shutil.which("bash")
    if found and not found.lower().endswith(os.path.join("system32", "bash.exe")):
        return found
    pytest.skip("no POSIX bash on this machine")


def _posix(p):
    return str(p).replace("\\", "/")


def _run(args, cwd, env_extra=None, timeout=60):
    env = dict(os.environ)
    env.update(env_extra or {})
    # decode as UTF-8; the assertions only look at ASCII fields
    return subprocess.run([_bash(), _posix(MONITOR)] + args, cwd=str(cwd), env=env,
                          capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout)


def _fields(line):
    parts = line.rstrip("\n").split(" | ")
    assert len(parts) == 4, line
    assert UTC.match(parts[0]), parts[0]
    assert parts[2] in ("train: alive", "train: none"), parts[2]
    return parts


def _fake_nvidia_smi(tmp_path, mig_used="29875"):
    """Fake nvidia-smi: the GPU row shows the whole card, the MIG row the slice."""
    p = tmp_path / "fake-nvidia-smi"
    p.write_text(
        "#!/usr/bin/env bash\n"
        "cat <<'EOF'\n"
        "+-----------------------------------------+\n"
        "|   0  NVIDIA A100 80GB          On       |\n"
        "| N/A   41C    P0   87W / 300W |   12345MiB /  81920MiB |\n"
        "| MIG devices:                            |\n"
        f"|  0    2   0   0  |   {mig_used}MiB / 40320MiB |  42   0 |\n"
        "+-----------------------------------------+\n"
        "EOF\n", encoding="utf-8", newline="\n")
    os.chmod(p, 0o755)
    return _posix(p)


def _train_log(logs, name, epochs, when):
    """A train log as tee writes it: tqdm progress and the epoch summary share
    one physical line, separated by carriage returns."""
    lines = []
    for e in range(1, epochs + 1):
        prog = "\r".join(f"  Epoch {e}:  {k * 50}%|{'#' * k}     | {k}/2 [00:0{k}<00:00]"
                         for k in range(3))
        lines.append(prog + f"\r  Epoch {e}/25 - Train Loss=0.1{e}, Val Loss=0.2{e}, "
                     f"Val macroF1=0.8{e}, microF1=0.9{e}, subsetAcc=0.7{e}  "
                     f"[lr=1.8e-05 26.{e} min peak 29.{e}/32.{e} GB "
                     f"branch|g*d|/|attn|=0.10/0.05 gate=0.4/0.4 |Wo|=1.2/1.1]\n")
        lines.append("  New best: F1=0.8\n")
    p = logs / name
    p.write_text("".join(lines), encoding="utf-8", newline="\n")
    os.utime(p, (when, when))
    return p


# gpu_monitor.sh


def test_once_prints_one_line_without_nvidia_smi_or_logs(tmp_path):
    r = _run(["--once"], tmp_path, {"NVIDIA_SMI": "/nonexistent/nvidia-smi"})
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("\n") == 1, r.stdout
    parts = _fields(r.stdout)
    assert parts[1] == "nvidia-smi: n/a"
    assert parts[3] == "epoch: n/a"
    assert not (tmp_path / "logs" / "gpu_monitor.log").exists()   # --once writes nothing


def test_once_reports_the_mig_row_and_the_last_epoch_line_of_the_newest_log(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    now = time.time()
    _train_log(logs, "o2_train_20260909-100000.log", epochs=3, when=now - 3600)   # older, 3 epochs
    _train_log(logs, "o2_train_20260909-120000.log", epochs=2, when=now)          # newest, 2 epochs
    _train_log(logs, "o2_eval_20260909-130000.log", epochs=5, when=now + 10)      # not a train log
    r = _run(["--once"], tmp_path, {"NVIDIA_SMI": _fake_nvidia_smi(tmp_path)})
    assert r.returncode == 0, r.stderr
    parts = _fields(r.stdout)
    assert parts[1] == "29875MiB / 40320MiB"                  # the MIG row, not the card's
    assert "81920" not in r.stdout
    assert parts[3].startswith("Epoch 2/25 "), parts[3]            # the newest log's last epoch
    assert "Train Loss=0.12, Val Loss=0.22" in parts[3]
    assert "peak 29.2/32.2 GB" in parts[3]
    assert parts[3].endswith("|Wo|=1.2/1.1]")                       # the whole line, to its end
    assert "Epoch 3/25" not in r.stdout and "Epoch 5/25" not in r.stdout
    assert "%|" not in r.stdout                                # no tqdm fragments


def test_once_without_a_mig_row_says_so(tmp_path):
    p = tmp_path / "laptop-nvidia-smi"
    p.write_text("#!/usr/bin/env bash\necho '| 0  RTX 3050 | 1234MiB / 4096MiB |'\n",
                 encoding="utf-8", newline="\n")
    os.chmod(p, 0o755)
    r = _run(["--once"], tmp_path, {"NVIDIA_SMI": _posix(p)})
    assert r.returncode == 0, r.stderr
    assert _fields(r.stdout)[1] == "mig: n/a"


def test_once_reports_a_timeout_when_nvidia_smi_hangs(tmp_path):
    """A hung nvidia-smi is reported as "mig: timeout" and must not stall the line."""
    p = tmp_path / "hung-nvidia-smi"
    p.write_text("#!/usr/bin/env bash\nexec sleep 8\n", encoding="utf-8", newline="\n")
    os.chmod(p, 0o755)
    t0 = time.time()
    r = _run(["--once"], tmp_path, {"NVIDIA_SMI": _posix(p), "NVIDIA_SMI_TIMEOUT": "1"})
    assert r.returncode == 0, r.stderr
    parts = _fields(r.stdout)
    assert parts[1] == "mig: timeout"
    assert parts[3] == "epoch: n/a"
    assert time.time() - t0 < 6, "the hung nvidia-smi stalled the line"


def test_loop_appends_one_line_per_interval_to_the_log(tmp_path):
    r = _run(["--interval", "1", "--count", "2"], tmp_path,
             {"NVIDIA_SMI": "/nonexistent/nvidia-smi"}, timeout=90)
    assert r.returncode == 0, r.stderr
    log = tmp_path / "logs" / "gpu_monitor.log"
    assert log.exists()
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        _fields(line + "\n")
    # a second run appends rather than truncates
    r = _run(["--interval", "1", "--count", "1"], tmp_path,
             {"NVIDIA_SMI": "/nonexistent/nvidia-smi"}, timeout=90)
    assert r.returncode == 0, r.stderr
    assert len(log.read_text(encoding="utf-8").splitlines()) == 3


def test_monitor_has_no_dependencies_beyond_the_coreutils():
    text = open(MONITOR, encoding="utf-8").read()
    for tool in ("python", "jq", "curl", "perl"):
        assert not re.search(rf"\b{tool}\b(?! -u main\.py)", text.replace("python -u main.py", "PYMAIN")), tool
