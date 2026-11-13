"""Per-target environments and the watchdog that runs a target in one (docs/DESIGN.md 5).

Ported from statdrift (MIT), src/statdrift/study.py at commit
45dc478c856d674e65bdbfbbadc339c544d118db (v0.1.0): one uv project per environment with a
committed lock, a child environment with one thread and a fixed hash seed, and a watchdog
that turns a hang or a crash into a row and resumes after it.
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGETS = Path(__file__).with_name("targets")
RUNNER = TARGETS / "runner.py"
ADAPTERS = TARGETS / "adapters"
CALL_TIMEOUT = 180.0  # seconds without a new call before the runner counts as hung
CALL_MARK = "statcensus-call "  # must match targets/runner.py
THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


@dataclass(frozen=True)
class Env:
    name: str
    adapter: str
    python: str
    pins: tuple[tuple[str, str], ...]
    runs: tuple[str, ...]
    sets: tuple[str, ...]
    battery: str  # census | drift
    index: str = ""
    gpu: bool = False
    chain: str = ""
    strd: tuple[str, ...] = ()
    runner: str = "python"  # a key of [runners] in configs/targets.toml
    julia: str = ""  # Julia version for runner = "julia"
    call_timeout: float = CALL_TIMEOUT


def load_config(root: Path = ROOT) -> dict:
    with (root / "configs" / "targets.toml").open("rb") as fh:
        return tomllib.load(fh)


def environments(config: dict) -> list[Env]:
    out = []
    for e in config["envs"]:
        out.append(
            Env(
                e["name"],
                e["adapter"],
                e.get("python", ""),
                tuple(sorted(e.get("pins", {}).items())),
                tuple(e["runs"]),
                tuple(e.get("sets", config["census_sets"])),
                "census",
                e.get("index", ""),
                bool(e.get("gpu", False)),
                strd=tuple(e.get("strd", ())),
                runner=e.get("runner", "python"),
                julia=e.get("julia", ""),
                call_timeout=float(e.get("call_timeout", CALL_TIMEOUT)),
            )
        )
    for c in config.get("chains", []):
        for v in c["versions"]:
            pins = tuple(sorted({(c["lib"], v), *c.get("fixed", {}).items()}))
            out.append(
                Env(
                    f"drift-{c['lib']}-{v}",
                    c["adapter"],
                    c["python"],
                    pins,
                    ("binary64/cpu",),
                    tuple(config["drift_sets"]),
                    "drift",
                    chain=c["lib"],
                )
            )
    return out


def select(envs: list[Env], only: list[str] | None) -> list[Env]:
    if not only:
        return envs
    exact = [e for e in envs if e.name in only]
    chosen = exact or [e for e in envs if any(o in e.name for o in only)]
    if not chosen:
        raise ValueError(f"no environment matches {only!r}")
    return chosen


def pyproject_text(env: Env, exclude_newer: str) -> str:
    deps = ", ".join(f'"{n}=={v}"' for n, v in env.pins)
    slug = env.name.replace(".", "-").replace("+", "-")
    text = (
        f'[project]\nname = "statcensus-env-{slug}"\nversion = "0"\n'
        f'requires-python = "=={env.python}.*"\ndependencies = [{deps}]\n\n'
        f'[tool.uv]\npackage = false\nexclude-newer = "{exclude_newer}"\n'
    )
    if env.index:
        lib = env.pins[0][0] if len(env.pins) == 1 else env.adapter
        text += (
            f'\n[[tool.uv.index]]\nname = "target"\nurl = "{env.index}"\nexplicit = true\n'
            f'\n[tool.uv.sources]\n{lib} = {{ index = "target" }}\n'
        )
    return text


def _uv(*args: str, cwd: Path) -> None:
    subprocess.run(["uv", *args], cwd=cwd, check=True)


def create_env(env: Env, root: Path = ROOT, sync: bool = True) -> None:
    """Write the env's project, lock it if the lock is missing or stale, and sync it. A
    Julia env instead gets the pinned Julia (downloaded and checksummed once, outside the
    repo) and instantiates its committed Manifest.toml."""
    if env.runner == "julia":
        from statcensus import julia

        julia.instantiate(root / "envs" / env.name, env.julia, root)
        return
    cfg = load_config(root)
    d = root / "envs" / env.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "pyproject.toml").write_text(
        pyproject_text(env, cfg["exclude_newer"]), encoding="utf-8", newline="\n"
    )
    _uv("lock", "--quiet", "--python", env.python, cwd=d)
    if sync:
        _uv("sync", "--quiet", "--frozen", "--python", env.python, cwd=d)


def check_lock(env: Env, root: Path = ROOT) -> None:
    if env.runner != "python":
        return  # a Julia Manifest.toml is the lock; Pkg.instantiate checks it
    _uv("lock", "--check", "--quiet", "--python", env.python, cwd=root / "envs" / env.name)


def python_of(env: Env, root: Path = ROOT) -> Path:
    venv = root / "envs" / env.name / ".venv"
    return venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def clean_env(env: Env, root: Path = ROOT) -> None:
    shutil.rmtree(root / "envs" / env.name / ".venv", ignore_errors=True)


def python_command(python: Path | str, adapter: str, root: Path = ROOT) -> list[str]:
    """The Python runner's command for an adapter (the ``[runners.python]`` template)."""
    env = Env("", adapter, "", (), (), (), "census")
    return runner_command(env, root, python=Path(python))


def runner_command(env: Env, root: Path = ROOT, python: Path | None = None) -> list[str]:
    """The command that runs ``env``'s target: its runner's template from
    ``configs/targets.toml`` ``[runners]`` with the placeholders filled in. statcensus
    appends the common arguments (``run_target``). Fails loudly when the interpreter is
    missing, before anything is started."""
    runners = load_config(root)["runners"]
    if env.runner not in runners:
        raise ValueError(f"{env.name}: unknown runner {env.runner!r}")
    fill = {
        "targets": str(Path(__file__).with_name("targets")),
        "env": str(root / "envs" / env.name),
        "adapter": env.adapter,
        "adapters": str(ADAPTERS),
    }
    if env.runner == "python":
        py = python or python_of(env, root)
        if not py.exists():
            raise FileNotFoundError(f"{env.name}: run `statcensus envs --only {env.name}` first")
        fill["python"] = str(py)
    if env.runner == "julia":
        from statcensus import julia

        fill["julia"] = str(julia.executable(env.julia))
    return [part.format(**fill) for part in runners[env.runner]["command"]]


def child_environ(runner: str = "python") -> dict[str, str]:
    """One thread and a fixed hash seed, so a run depends only on the pinned packages."""
    environ = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    environ |= dict.fromkeys(THREAD_LIMITS, "1")
    environ["PYTHONHASHSEED"] = "0"
    environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    if runner == "julia":
        from statcensus import julia

        environ |= julia.environ()
    return environ


def _kill_tree(proc: subprocess.Popen) -> None:
    """A Windows venv python.exe is a launcher that starts the real interpreter, so killing
    only it leaves the runner alive with the file open."""
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False
        )
    proc.kill()


def _pump(stream, sink: queue.Queue) -> None:
    for line in stream:
        if line.startswith(CALL_MARK):
            sink.put(line)
    sink.put(None)


def _trim_torn(path: Path) -> None:
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        path.write_bytes(data[: data.rfind(b"\n") + 1])


def run_target(
    command: list[str],
    vectors: Path | None,
    out: Path,
    fmt: str,
    device: str,
    *,
    target: str,
    vectors_sha256: str,
    timeout: float = CALL_TIMEOUT,
    tasks: Path | None = None,
    log=print,
    runner: str = "python",
) -> dict[str, int]:
    """Run or resume one results file with a runner ``command`` (any language: it gets the
    common arguments below and must honour the results-file contract and the call mark). A
    call that hangs or kills the process becomes a row (``Timeout`` or ``Crash:<code>``) and
    the runner restarts after it."""
    out.parent.mkdir(parents=True, exist_ok=True)
    pending = Path(str(out) + ".pending")
    failures = {"timeouts": 0, "crashes": 0}
    while True:
        cmd = [
            *command,
            *(["--tasks", str(tasks)] if tasks else ["--vectors", str(vectors)]),
            "--out",
            str(out),
            "--format",
            fmt,
            "--device",
            device,
            "--target",
            target,
            "--vectors-sha256",
            vectors_sha256,
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            errors="replace",
            env=child_environ(runner),
            cwd=out.parent,
        )
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=_pump, args=(proc.stdout, lines), daemon=True).start()
        started = hung = False
        while True:
            try:
                line = lines.get(timeout=timeout if started else max(timeout, 600.0))
            except queue.Empty:
                _kill_tree(proc)
                while lines.get() is not None:  # wait until every holder of the pipe exits
                    pass
                hung = True
                break
            if line is None:
                break
            started = True
        code = proc.wait()
        if code == 0 and not hung:
            return failures
        if not started:
            raise RuntimeError(
                f"{out.name}: the runner stopped before its first call (exit {code})"
            )
        reason = "Timeout" if hung else f"Crash:{code}"
        failures["timeouts" if hung else "crashes"] += 1
        call = json.loads(pending.read_text(encoding="utf-8"))
        log(f"{out.name}: {call['id']} {call['api']}: {reason}")
        _trim_torn(out)
        with out.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps({**call, "error": reason}, sort_keys=True) + "\n")
        pending.unlink()


@contextmanager
def env_lock(name: str, root: Path = ROOT) -> Iterator[None]:
    """Refuse a second concurrent run in one environment: two writers would interleave rows
    in one results file (statdrift's run lock, per environment)."""
    path = root / "runs" / "locks" / f"{name}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.touch(exist_ok=False)
    except FileExistsError:
        raise RuntimeError(
            f"{path} exists: another run is active, or delete a stale lock"
        ) from None
    try:
        yield
    finally:
        path.unlink()
