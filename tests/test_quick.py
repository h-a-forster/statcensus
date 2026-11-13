"""The quick battery's release choice and its change classification (finding 3 of the
2026-11-13 review: noise near the tolerance must not fail the weekly job)."""

from datetime import UTC, datetime

from statcensus.census import FileScore
from statcensus.enclose import enclose_point
from statcensus.points import parse_id
from statcensus.quick import compare, newest_release
from statcensus.score import score_row
from statcensus.vectors import make_vector


def test_newest_release_is_final_unyanked_and_a_week_old():
    def f(t, yanked=False):
        return [{"upload_time_iso_8601": t, "yanked": yanked}]

    data = {
        "releases": {
            "1.9.0": f("2026-01-01T00:00:00Z"),
            "1.10.0": f("2026-10-01T00:00:00Z"),
            "1.11.0rc1": f("2026-10-20T00:00:00Z"),
            "1.10.1": f("2026-10-25T00:00:00Z", yanked=True),
            "1.11.0": f("2026-11-10T00:00:00Z"),  # newer than the cutoff
            "1.12.0": [],
        }
    }
    cutoff = datetime(2026, 11, 6, tzinfo=UTC)
    assert newest_release("x", cutoff, fetch=lambda url: data) == "1.10.0"


def _files(values: dict[str, str]) -> list[FileScore]:
    rows = []
    for pid, value in values.items():
        pt = parse_id(pid)
        v = make_vector(pt, "binary64", enclose_point(pt))
        rec = {"id": pid, "api": "f", "value": value, "dtype": "float64"}
        rows.append(score_row(rec, v, "binary64"))
    meta = {"format": "binary64", "device": "cpu", "adapter": "x"}
    return [FileScore("e", "quick", meta, "grid", rows)]


def test_a_verdict_flip_by_a_few_ulps_is_marginal_and_a_real_one_is_not():
    true = 0.5266015314436506  # chi2.cdf(df=50;x=50)
    edge = true * (1 + 1e-12)  # on the tolerance boundary
    near = (edge - true) / 2
    a = _files({"chi2.cdf(df=50.0;x=50.0)": (true + near * 1.999).hex(),
                "norm.cdf(x=-1.0)": (0.15865525393145707).hex()})  # fmt: skip
    b = _files({"chi2.cdf(df=50.0;x=50.0)": (true + near * 2.001).hex(),
                "norm.cdf(x=-1.0)": (0.15).hex()})  # fmt: skip
    c = compare(a, b)
    kinds = sorted(r[0] for r in c["rows"])
    assert c["n"] == 2 and c["marginal"] == 1
    assert kinds == ["marginal regression", "regression"]
