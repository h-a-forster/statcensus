"""Numbers that cannot drift (audit section 5.5): every table row and every prose line with a
number in README.md is copied from the generated scoreboard, and the committed summaries
regenerate exactly from the committed inputs. CI also runs `statcensus report` and
`git diff --exit-code results/`."""

import json
import re
import shutil
from pathlib import Path

from statcensus.report import generate

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ("census.csv", "wrong.csv", "functions.csv", "drift.csv", "drift-changes.csv",
             "gpu.csv", "gpu-differences.csv", "summary.json", "scoreboard.md",
             "strd/scores.csv")  # fmt: skip
#: README sections that describe the design (constants, commands), not results.
DESIGN_SECTIONS = ("## How it works", "## Run it", "## Licence")
#: A number: digits not inside an identifier such as binary64, f32 or cu132.
NUMBER = re.compile(r"(?<![A-Za-z_\d])\d")


def _table_rows(text: str) -> list[str]:
    return [
        ln.strip()
        for ln in text.splitlines()
        if ln.startswith("|") and not set(ln.strip()) <= set("|-: ")
    ]


def _result_prose(text: str) -> list[str]:
    """README lines outside tables, code blocks and design sections that contain a digit."""
    out, fence, section = [], False, ""
    for ln in text.splitlines():
        if ln.startswith("```"):
            fence = not fence
            continue
        if ln.startswith("## "):
            section = ln.strip()
        if fence or ln.startswith("|") or section in DESIGN_SECTIONS or ln.startswith("#"):
            continue
        if NUMBER.search(ln):
            out.append(ln.strip())
    return out


def test_readme_tables_are_copied_from_the_scoreboard():
    board = set(_table_rows((ROOT / "results" / "scoreboard.md").read_text(encoding="utf-8")))
    rows = _table_rows((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(rows) >= 10, "README should carry the headline and outcomes tables"
    stale = [r for r in rows if r not in board and "(by hand)" not in r]
    assert not stale, "README rows not in results/scoreboard.md:\n" + "\n".join(stale)


def test_readme_prose_numbers_are_copied_from_the_scoreboard():
    """A sentence in the README that states a result is a generated line of the scoreboard
    ("What stands out" and the notes), copied verbatim; design constants live in the design
    sections."""
    board = {
        ln.strip() for ln in (ROOT / "results" / "scoreboard.md").read_text("utf-8").splitlines()
    }
    prose = _result_prose((ROOT / "README.md").read_text(encoding="utf-8"))
    assert prose, "the README should state results"
    stale = [ln for ln in prose if ln not in board and "(by hand)" not in ln]
    assert not stale, "README lines with numbers not in results/scoreboard.md:\n" + "\n".join(stale)


def test_summaries_regenerate_exactly(tmp_path):
    """Also reproduces the weekly outcomes job: a refresh that moves only the fetch date
    leaves summary.json byte-identical and changes only the scoreboard's 'Snapshot of' line
    (which the job ignores with `git diff -I '^Snapshot of'`)."""
    for d in ("vectors", "configs", "results/raw", "results/strd/raw"):
        shutil.copytree(ROOT / d, tmp_path / d)
    for f in ("results/strd/reference.csv", "results/upstream.json"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    up = tmp_path / "results" / "upstream.json"
    snap = json.loads(up.read_text(encoding="utf-8"))
    snap["fetched"] = "2099-01-01"
    up.write_text(json.dumps(snap, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    generate(tmp_path)
    for name in GENERATED:
        ours = (tmp_path / "results" / name).read_bytes()
        theirs = (ROOT / "results" / name).read_bytes()
        if name == "scoreboard.md":
            a, b = ours.decode().splitlines(), theirs.decode().splitlines()
            assert len(a) == len(b), "results/scoreboard.md is stale"
            diff = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
            assert all(x.startswith("Snapshot of") for x, _ in diff), "scoreboard.md is stale"
            continue
        assert ours == theirs, f"results/{name} is stale"
