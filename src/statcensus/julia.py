"""The pinned Julia for ``runner = "julia"`` targets (docs/DESIGN.md 5).

No system install: the official build of the exact version pinned in ``configs/targets.toml``
is downloaded once from julialang-s3, checked against ``configs/julia-<version>.sha256`` (the
official checksum file, committed), unpacked into the cache outside the repository and run
from there. Packages come from the env's committed ``Manifest.toml`` (versions and tree
hashes pinned) into a depot in the same cache. ``STATCENSUS_CACHE`` moves the cache
(default ``~/.cache/statcensus``).
"""

from __future__ import annotations

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

S3 = "https://julialang-s3.julialang.org/bin"


def cache_dir() -> Path:
    return Path(os.environ.get("STATCENSUS_CACHE", Path.home() / ".cache" / "statcensus"))


def asset(version: str) -> tuple[str, str]:
    """(url, file name) of the official build for this machine."""
    mm = ".".join(version.split(".")[:2])
    machine = platform.machine().lower()
    if sys.platform == "win32" and machine in ("amd64", "x86_64"):
        name = f"julia-{version}-win64.zip"
        return f"{S3}/winnt/x64/{mm}/{name}", name
    if sys.platform.startswith("linux") and machine in ("x86_64", "amd64"):
        name = f"julia-{version}-linux-x86_64.tar.gz"
        return f"{S3}/linux/x64/{mm}/{name}", name
    if sys.platform.startswith("linux") and machine in ("aarch64", "arm64"):
        name = f"julia-{version}-linux-aarch64.tar.gz"
        return f"{S3}/linux/aarch64/{mm}/{name}", name
    if sys.platform == "darwin" and machine == "arm64":
        name = f"julia-{version}-macaarch64.tar.gz"
        return f"{S3}/mac/aarch64/{mm}/{name}", name
    if sys.platform == "darwin":
        name = f"julia-{version}-mac64.tar.gz"
        return f"{S3}/mac/x64/{mm}/{name}", name
    raise RuntimeError(f"no official Julia build known for {sys.platform} {machine}")


def checksums(version: str, root: Path) -> dict[str, str]:
    path = root / "configs" / f"julia-{version}.sha256"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sha, name = line.split()
            out[name.lstrip("*")] = sha
    return out


def home(version: str) -> Path:
    return cache_dir() / "julia" / f"julia-{version}"


def executable(version: str) -> Path:
    exe = home(version) / "bin" / ("julia.exe" if sys.platform == "win32" else "julia")
    if not exe.exists():
        raise FileNotFoundError(f"Julia {version} is not installed: run `statcensus envs`")
    return exe


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unpack(archive: Path, dest: Path) -> None:
    """Unpack into ``dest`` (a fresh folder), refusing members that escape it."""
    dest.mkdir(parents=True)
    base = dest.resolve()
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for m in z.namelist():
                if not (base / m).resolve().is_relative_to(base):
                    raise RuntimeError(f"{archive.name}: member escapes the folder: {m}")
            z.extractall(dest)
    else:
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")


def ensure(version: str, root: Path) -> Path:
    """Download (once), verify and unpack the pinned Julia; return its executable."""
    exe = home(version) / "bin" / ("julia.exe" if sys.platform == "win32" else "julia")
    if exe.exists():
        return exe
    url, name = asset(version)
    want = checksums(version, root).get(name)
    if want is None:
        raise RuntimeError(f"configs/julia-{version}.sha256 has no entry for {name}")
    dl = cache_dir() / "julia" / f"dl-{version}"
    dl.mkdir(parents=True, exist_ok=True)
    archive = dl / name
    if not archive.exists() or _sha256(archive) != want:
        part = dl / (name + ".part")
        # curl uses the OS TLS stack (see AGENTS.md, Traps, on Python's OpenSSL here).
        subprocess.run(["curl", "-fsSL", "-o", str(part), url], check=True)
        part.replace(archive)
    got = _sha256(archive)
    if got != want:
        raise RuntimeError(f"{name}: sha256 {got} differs from the official {want}")
    tmp = cache_dir() / "julia" / f"unpack-{version}"
    shutil.rmtree(tmp, ignore_errors=True)
    _unpack(archive, tmp)
    inner = tmp / f"julia-{version}"
    if not inner.exists():
        raise RuntimeError(f"{name}: no julia-{version} folder inside")
    inner.replace(home(version))
    shutil.rmtree(tmp, ignore_errors=True)
    return exe


def environ(offline: bool = True) -> dict[str, str]:
    """Depot in the cache, one thread; offline at run time so a run never resolves."""
    env = {
        "JULIA_DEPOT_PATH": str(cache_dir() / "julia" / "depot"),
        "JULIA_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    if offline:
        env["JULIA_PKG_OFFLINE"] = "true"
    return env


def instantiate(env_dir: Path, version: str, root: Path) -> None:
    """Install exactly the committed Manifest.toml of ``env_dir`` and precompile it."""
    exe = ensure(version, root)
    environ_ = {**os.environ, **environ(offline=False)}
    code = "using Pkg; Pkg.instantiate(); Pkg.precompile()"
    subprocess.run(
        [str(exe), "--startup-file=no", f"--project={env_dir}", "-e", code],
        check=True,
        env=environ_,
    )
