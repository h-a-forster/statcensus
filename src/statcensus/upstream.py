"""Upstream outcomes: a read-only ``gh api`` snapshot and the table built from it.

``refresh`` is the only networked step and runs outside the number check: CI rebuilds the
table from the committed ``results/upstream.json``, so the table changes only when someone
refreshes the snapshot on purpose (the weekly job does, and fails on a change).
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from statcensus.envs import ROOT


def _gh(path: str) -> object:
    env = {**os.environ, "MSYS_NO_PATHCONV": "1"}
    out = subprocess.run(
        ["gh", "api", path], capture_output=True, text=True, env=env, check=True, encoding="utf-8"
    )
    return json.loads(out.stdout)


def _linked_prs(repo: str, number: int) -> list[dict]:
    events = _gh(f"repos/{repo}/issues/{number}/timeline?per_page=100")
    prs = []
    for e in events:  # type: ignore[union-attr]
        src = (e.get("source") or {}).get("issue") or {}
        if e.get("event") == "cross-referenced" and "pull_request" in src:
            pr = src["pull_request"]
            prs.append(
                {
                    "number": src["number"],
                    "repo": src["repository"]["full_name"],
                    "state": src["state"],
                    "merged_at": pr.get("merged_at"),
                }
            )
    closing = [
        e.get("commit_id") for e in events if e.get("event") == "closed" and e.get("commit_id")
    ]  # type: ignore[union-attr]
    for c in closing:
        prs.append({"commit": c})
    return prs


def refresh(root: Path = ROOT) -> dict:
    with (root / "configs" / "upstream.toml").open("rb") as fh:
        cfg = tomllib.load(fh)
    items = []
    for it in cfg["issues"]:
        d = _gh(f"repos/{it['repo']}/issues/{it['number']}")
        items.append(
            {
                "repo": it["repo"],
                "number": it["number"],
                "finding": it["finding"],
                "filed": it["filed"],
                "title": d["title"],
                "state": d["state"],  # type: ignore[index]
                "state_reason": d.get("state_reason"),
                "created_at": d["created_at"],  # type: ignore[union-attr,index]
                "closed_at": d.get("closed_at"),
                "comments": d["comments"],  # type: ignore[union-attr,index]
                "labels": sorted(lb["name"] for lb in d["labels"]),  # type: ignore[index]
                "linked": _linked_prs(it["repo"], it["number"]),
            }
        )
    snap = {"fetched": datetime.now(UTC).strftime("%Y-%m-%d"), "issues": items}
    path = root / "results" / "upstream.json"
    path.write_text(
        json.dumps(snap, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return snap


def outcome(it: dict) -> str:
    merged = [p for p in it["linked"] if p.get("merged_at")]
    open_prs = [p for p in it["linked"] if p.get("state") == "open"]
    if it["state"] == "closed":
        if it.get("state_reason") == "completed" and (
            merged or any("commit" in p for p in it["linked"])
        ):
            ref = f" (PR #{merged[0]['number']})" if merged else ""
            return f"fixed{ref}, closed {it['closed_at'][:10]}"
        return f"closed ({it.get('state_reason') or 'no reason'}) {it['closed_at'][:10]}"
    if open_prs:
        return "open, fix proposed (" + ", ".join(f"PR #{p['number']}" for p in open_prs) + ")"
    return "open"


def _hours(it: dict) -> str:
    if not it.get("closed_at"):
        return "-"
    a = datetime.fromisoformat(it["created_at"].replace("Z", "+00:00"))
    b = datetime.fromisoformat(it["closed_at"].replace("Z", "+00:00"))
    return f"{(b - a).total_seconds() / 3600:.1f} h"


def upstream_table(root: Path = ROOT) -> dict:
    path = root / "results" / "upstream.json"
    if not path.exists():
        return {
            "fetched": None,
            "rows": [],
            "markdown": ["No snapshot: run `statcensus upstream --refresh`."],
        }
    snap = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for it in snap["issues"]:
        rows.append(
            {
                "issue": f"{it['repo']}#{it['number']}",
                "finding": it["finding"],
                "filed": it["filed"],
                "outcome": outcome(it),
                "time_to_close": _hours(it),
                "labels": ", ".join(it["labels"]) or "-",
            }
        )
    md = [
        f"Snapshot of {snap['fetched']} from `gh api` (`results/upstream.json`).",
        "",
        "| Issue | Finding | Filed | Outcome | Time to close | Labels |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['issue']} | {r['finding']} | {r['filed']} | {r['outcome']} | "
            f"{r['time_to_close']} | {r['labels']} |"
        )
    return {"fetched": snap["fetched"], "rows": rows, "markdown": md}
