"""Numbers that cannot drift (audit section 5.5): every table row in README.md is copied
from the generated scoreboard, and the committed summaries regenerate exactly from the
committed inputs. CI also runs `statcensus report` and `git diff --exit-code results/`."""

import shutil
from pathlib import Path

from statcensus.report import generate

ROOT = Path(__file__).resolve().parents[1]
GENERATED = ("census.csv", "wrong.csv", "drift.csv", "drift-changes.csv", "gpu.csv",
             "gpu-differences.csv", "summary.json", "scoreboard.md", "strd/scores.csv")  # fmt: skip


def _table_rows(text: str) -> list[str]:
    return [
        ln.strip()
        for ln in text.splitlines()
        if ln.startswith("|") and not set(ln.strip()) <= set("|-: ")
    ]


def test_readme_tables_are_copied_from_the_scoreboard():
    board = set(_table_rows((ROOT / "results" / "scoreboard.md").read_text(encoding="utf-8")))
    rows = _table_rows((ROOT / "README.md").read_text(encoding="utf-8"))
    assert len(rows) >= 10, "README should carry the headline and outcomes tables"
    stale = [r for r in rows if r not in board and "(by hand)" not in r]
    assert not stale, "README rows not in results/scoreboard.md:\n" + "\n".join(stale)


def test_summaries_regenerate_exactly(tmp_path):
    for d in ("vectors", "configs", "results/raw", "results/strd/raw"):
        shutil.copytree(ROOT / d, tmp_path / d)
    for f in ("results/strd/reference.csv", "results/upstream.json"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, tmp_path / f)
    generate(tmp_path)
    for name in GENERATED:
        ours = (tmp_path / "results" / name).read_bytes()
        assert ours == (ROOT / "results" / name).read_bytes(), f"results/{name} is stale"
