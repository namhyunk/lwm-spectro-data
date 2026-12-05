"""
Analysis: Generation timeline of Dropbox LWM-Spectro-Data cities vs. generator commits (H4)
Date: 2026-12-04
Related progress log: docs/progress/261204_dropbox_v1_repro.md  (Step 1, A5)

Problem:
    Before commit e11173d (2025-09-23 17:49:41 -0700) every city silently used city_1_losangeles
    channels. If any released city was generated before that commit, its L2 reference distribution
    is "LA channels", not its own city. Also flags cities generated long after 2025-09-23 (possible
    uncommitted working-tree changes) and checks completeness (22 MCS x 21 conditions = 462 files/city).

    Generation time = the <YYYY-MM-DD_HH-MM-SS> folder in each file path (datetime.now() on the
    generation machine, Arizona local time = UTC-7, same as the commit timestamps below).

Judgment Criteria:
    H4 ACCEPT  : every observed file of every city has timestamp > 2025-09-23 17:49:41.
    H4 REJECT  : any file earlier than that.
    Completeness: a city is COMPLETE iff it has exactly 462 distinct (std,mod,rate,snr,mob) conditions
                  and no condition appears with more than one timestamp.
    Partial input (listing truncated) => verdict limited to observed cities; say so explicitly.

Conclusion (run 1, 2026-12-04, partial rclone listing: 171 lines, timeout under Dropbox rate limits):
    18/20 cities observed; all observed timestamps are after e11173d (earliest city_0 2025-09-23_18-48-03).
    Cities 0-4 were generated sequentially by one process (~8 h/city) = 67243db scenarios list;
    city_6/7 ran concurrently (second process); city_19 was generated 2025-10-08..09 (two weeks later).
    city_8, city_9 not observed. Completeness not assessable from a partial listing (except city_0: 462/462,
    from the separate city_0 listing).
    Decision: H4 ACCEPT for 18 observed cities (INVESTIGATE FURTHER: city_8, city_9; re-run on full mirror).

Conclusion (run 2, 2026-12-05, --root on the full local mirror, 9,240 files):
    20/20 cities COMPLETE (462 conditions each, no duplicate timestamps); all post-fix -> H4 ACCEPT.
    Four generation processes (sequential cities, ~7-8 h/city):
      A: city_0 -> 1 -> 2 -> 3 -> 4           2025-09-23 18:46 .. 09-25 10:31  (= 67243db scenarios list)
      B: city_6 -> 7 -> 8 -> ... -> 14        2025-09-23 19:07 .. 09-26 14:59
      C: city_5 -> 15 -> 16 -> 17 -> 18       2025-09-26 22:26 .. 09-28 09:46
      D: city_19                              2025-10-08 18:56 .. 10-09 01:54  (10 days later)
    No commits between 67243db (09-23 19:00) and 65bd966 (11-06), but B/C/D ran with edited city lists
    (uncommitted). Verify L2 on one city per process (B: city_8, C: city_17, D: city_19) — Step 3 V-b.

Usage:
    python analyze/261204_city_timeline.py --listing docs/data/dropbox_listing_partial_20261204.txt
    python analyze/261204_city_timeline.py --root /scratch/$USER/lwm_spectro_dropbox
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import re
from pathlib import Path

COMMITS = {  # Arizona local time (UTC-7), from `git log --date=iso`
    "e11173d (scenario tracking fix)": dt.datetime(2025, 9, 23, 17, 49, 41),
    "67243db (raise on missing scenario)": dt.datetime(2025, 9, 23, 19, 0, 10),
    "65bd966 (next commit, notebook only)": dt.datetime(2025, 11, 6, 11, 28, 32),
}
FIX_TIME = COMMITS["e11173d (scenario tracking fix)"]
TS_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})$")
EXPECTED_PER_CITY = 22 * 21


def iter_paths_from_listing(listing: Path):
    """Yield relative paths from `rclone lsl` output (size date time path)."""
    for line in listing.read_text().splitlines():
        parts = line.split(maxsplit=3)
        if len(parts) == 4:
            yield parts[3]


def iter_paths_from_root(root: Path):
    for p in root.glob("city_*/**/spectrogram_*.pkl"):
        yield str(p.relative_to(root))


def parse(rel: str):
    """city/std/mod/rate/SNR/mob/win/samples/FFT/<ts>/spectrograms/file.pkl -> (city, cond, ts)."""
    parts = rel.split("/")
    if not parts[0].startswith("city_") or not rel.endswith(".pkl"):
        return None
    ts_idx = [i for i, x in enumerate(parts) if TS_RE.match(x)]
    if len(ts_idx) != 1:
        raise ValueError(f"unexpected path layout (timestamp folder count != 1): {rel}")
    i = ts_idx[0]
    cond = tuple(parts[1:6])  # std, mod, rate, SNR, mobility
    ts = dt.datetime.strptime(parts[i], "%Y-%m-%d_%H-%M-%S")
    return parts[0], cond, ts


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--listing", type=Path)
    g.add_argument("--root", type=Path)
    args = ap.parse_args()

    paths = iter_paths_from_listing(args.listing) if args.listing else iter_paths_from_root(args.root)
    per_city: dict[str, dict] = collections.defaultdict(lambda: {"ts": [], "conds": collections.defaultdict(set)})
    for rel in paths:
        r = parse(rel)
        if r is None:
            continue
        city, cond, ts = r
        per_city[city]["ts"].append(ts)
        per_city[city]["conds"][cond].add(ts)

    def city_key(c: str) -> int:
        return int(c.split("_")[1])

    print(f"{'city':22s} {'files':>5s} {'conds':>5s} {'dup':>3s} {'first':>19s} {'last':>19s}  status")
    pre_fix, n_files = [], 0
    for city in sorted(per_city, key=city_key):
        d = per_city[city]
        ts = sorted(d["ts"])
        n_files += len(ts)
        dups = sum(1 for v in d["conds"].values() if len(v) > 1)
        complete = "COMPLETE" if (len(d["conds"]) == EXPECTED_PER_CITY and dups == 0) else "partial/unknown"
        flag = "PRE-FIX!" if ts[0] <= FIX_TIME else "post-fix"
        if ts[0] <= FIX_TIME:
            pre_fix.append(city)
        print(f"{city:22s} {len(ts):5d} {len(d['conds']):5d} {dups:3d} {ts[0]:%Y-%m-%d %H:%M:%S} {ts[-1]:%Y-%m-%d %H:%M:%S}  {flag}, {complete}")

    expected = {f"city_{i}" for i in range(20)}
    seen = {"_".join(c.split("_")[:2]) for c in per_city}
    print(f"\nfiles parsed: {n_files}; cities observed: {len(per_city)}/20; missing: {sorted(expected - seen, key=lambda s: int(s.split('_')[1]))}")
    for name, t in COMMITS.items():
        print(f"commit {name:40s} {t:%Y-%m-%d %H:%M:%S}")
    verdict = "REJECT" if pre_fix else ("ACCEPT (observed cities only)" if seen != expected else "ACCEPT")
    print(f"\nH4 verdict: {verdict}; pre-fix cities: {pre_fix or 'none'}")


if __name__ == "__main__":
    main()
