"""Fetch Starlink GP (TLE) history from Space-Track for the Starlink Drag Index.

Steps
  --select-only  satcat + two gp_history snapshots -> data/starlink/selected.csv
  --download     gp_history 2019-2024 for selected IDs, in batches -> raw/ -> gp_history.parquet
  --dry-run      print the planned requests; no login, no network

Space-Track rules followed (https://www.space-track.org/documentation):
  * < 30 requests/min and < 300/hr; here >= 3 s between requests, <= 20/min, <= 200/hr,
    tracked across runs in data/starlink/.request_times.json
  * gp_history is "1 / lifetime" per object: every batch is saved raw and never re-fetched
  * comma-delimited ID lists instead of one request per satellite

Credentials come from .env (SPACETRACK_USER, SPACETRACK_PASS) and are never printed or logged.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "starlink"
RAW = OUT / "raw"
BASE = "https://www.space-track.org"
LOGIN_URL = f"{BASE}/ajaxauth/login"
LOGOUT_URL = f"{BASE}/ajaxauth/logout"
QUERY = f"{BASE}/basicspacedata/query"
EARTH_R_KM = 6378.137

# Reference epochs used to check each candidate's orbit: just before the
# Feb 2022 storm and just before the May 2024 Gannon storm.
SNAPSHOTS = {
    "2022-01": ("2022-01-20", "2022-01-22"),
    "2024-04": ("2024-04-25", "2024-04-27"),
}

KEEP_COLS = [
    "NORAD_CAT_ID", "OBJECT_NAME", "EPOCH", "CREATION_DATE", "GP_ID",
    "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT",
    "SEMIMAJOR_AXIS", "PERIAPSIS", "APOAPSIS",
    "TLE_LINE0", "TLE_LINE1", "TLE_LINE2",
]
FLOAT_COLS = [
    "MEAN_MOTION", "ECCENTRICITY", "INCLINATION", "RA_OF_ASC_NODE",
    "ARG_OF_PERICENTER", "MEAN_ANOMALY", "BSTAR", "MEAN_MOTION_DOT",
    "SEMIMAJOR_AXIS", "PERIAPSIS", "APOAPSIS",
]

log = logging.getLogger("fetch_tles")


# ----------------------------------------------------------------- utilities
def setup_logging() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(OUT / "fetch.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)


def load_credentials() -> tuple[str, str]:
    env = ROOT / ".env"
    try:
        from dotenv import dotenv_values
        vals = dotenv_values(env)
    except ImportError:  # fall back to a minimal parser
        vals = {}
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip("'\"")
    user, pw = vals.get("SPACETRACK_USER"), vals.get("SPACETRACK_PASS")
    if not user or not pw:
        sys.exit(f"Missing SPACETRACK_USER / SPACETRACK_PASS in {env}")
    return user, pw


class RateLimiter:
    """>= min_gap s between requests, caps per minute/hour, persisted across runs."""

    def __init__(self, path: Path, min_gap=3.5, per_min=20, per_hour=200):
        self.path, self.min_gap, self.per_min, self.per_hour = path, min_gap, per_min, per_hour
        try:
            self.times = [t for t in json.loads(path.read_text()) if t > time.time() - 3600]
        except Exception:
            self.times = []

    def wait(self) -> None:
        while True:
            now = time.time()
            self.times = [t for t in self.times if t > now - 3600]
            waits = [0.0]
            if self.times:
                waits.append(self.times[-1] + self.min_gap - now)
            last_min = [t for t in self.times if t > now - 60]
            if len(last_min) >= self.per_min:
                waits.append(last_min[0] + 60 - now + 1)
            if len(self.times) >= self.per_hour:
                waits.append(self.times[0] + 3600 - now + 1)
            w = max(waits)
            if w <= 0:
                break
            if w > 10:
                log.info("rate limit: sleeping %.0f s", w)
            time.sleep(w)
        self.times.append(time.time())
        self.path.write_text(json.dumps(self.times))


class SpaceTrack:
    def __init__(self, dry_run: bool):
        self.dry_run = dry_run
        self.limiter = RateLimiter(OUT / ".request_times.json")
        self.session = None
        self.n_requests = 0

    def login(self) -> None:
        if self.dry_run:
            print(f"[dry-run] POST {LOGIN_URL}  (identity/password from .env)")
            return
        import requests
        user, pw = load_credentials()
        self.session = requests.Session()
        self.limiter.wait()
        r = self.session.post(LOGIN_URL, data={"identity": user, "password": pw}, timeout=60)
        self.n_requests += 1
        if r.status_code != 200 or "Failed" in r.text:
            sys.exit(f"Space-Track login failed (HTTP {r.status_code}). Check .env.")
        log.info("logged in")

    def logout(self) -> None:
        if self.dry_run or self.session is None:
            return
        try:
            self.limiter.wait()
            self.session.get(LOGOUT_URL, timeout=30)
            self.n_requests += 1
        finally:
            log.info("logged out (%d requests this run)", self.n_requests)

    def get(self, path: str, retries: int = 3) -> str | None:
        url = f"{QUERY}/{path}"
        if self.dry_run:
            print(f"[dry-run] GET {url}")
            return None
        for attempt in range(1, retries + 1):
            self.limiter.wait()
            t0 = time.time()
            try:
                r = self.session.get(url, timeout=900)
            except Exception as e:  # network error
                log.warning("request error (%s), attempt %d/%d", type(e).__name__, attempt, retries)
                time.sleep(60 * attempt)
                continue
            self.n_requests += 1
            body = r.text
            log.info("GET %s -> %d, %.1f MB, %.0f s", path[:160], r.status_code,
                     len(body) / 1e6, time.time() - t0)
            if r.status_code == 401:
                log.warning("session expired; logging in again")
                self.login()
                continue
            if "rate limit" in body[:500].lower():
                log.warning("Space-Track rate-limit message; sleeping 10 min")
                time.sleep(600)
                continue
            if r.status_code != 200 or body.lstrip().startswith('{"error"'):
                log.warning("HTTP %d: %s", r.status_code, body[:300])
                time.sleep(60 * attempt)
                continue
            return body
        raise RuntimeError(f"giving up on {path[:160]}")


# ----------------------------------------------------------------- selection
def satcat_path() -> str:
    return ("class/satcat/SATNAME/~~STARLINK/OBJECT_TYPE/PAYLOAD/LAUNCH_YEAR/2019--2021"
            "/orderby/NORAD_CAT_ID%20asc/format/json")


def snapshot_path(lo: int, hi: int, start: str, end: str) -> str:
    return (f"class/gp_history/NORAD_CAT_ID/{lo}--{hi}/EPOCH/{start}--{end}"
            "/orderby/NORAD_CAT_ID%20asc/format/csv")


def cached(name: str, fetch) -> str | None:
    """Return cached raw text (gzip) or fetch once and cache it."""
    p = RAW / name
    if p.exists():
        log.info("using cached %s", p.name)
        return gzip.decompress(p.read_bytes()).decode()
    text = fetch()
    if text is not None:
        RAW.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(text.encode()))
    return text


def peak(values: np.ndarray, lo: float, hi: float, width: float) -> float:
    v = values[(values >= lo) & (values <= hi)]
    bins = np.arange(lo, hi + width, width)
    counts, edges = np.histogram(v, bins=bins)
    i = int(np.argmax(counts))
    return float(np.median(v[(v >= edges[i]) & (v < edges[i + 1])]))


def select(st: SpaceTrack, args) -> pd.DataFrame | None:
    text = cached("satcat_starlink_2019_2021.json.gz", lambda: st.get(satcat_path()))
    if text is None:  # dry run without cache
        for k, (a, b) in SNAPSHOTS.items():
            st.get(snapshot_path(44235, 51000, a, b))
        return None
    sc = pd.DataFrame(json.loads(text))
    sc = sc[sc["SATNAME"].str.upper().str.startswith("STARLINK")]
    sc["NORAD_CAT_ID"] = sc["NORAD_CAT_ID"].astype(int)
    sc["DECAY"] = pd.to_datetime(sc["DECAY"], errors="coerce")
    n_all = len(sc)
    sc = sc[sc["DECAY"].isna() | (sc["DECAY"] > pd.Timestamp(args.min_decay))]
    log.info("satcat: %d STARLINK payloads launched 2019-2021, %d not decayed before %s",
             n_all, len(sc), args.min_decay)
    lo, hi = int(sc["NORAD_CAT_ID"].min()), int(sc["NORAD_CAT_ID"].max())

    snaps = {}
    for key, (a, b) in SNAPSHOTS.items():
        t = cached(f"snapshot_{key}.csv.gz", lambda a=a, b=b: st.get(snapshot_path(lo, hi, a, b)))
        if t is None:
            return None
        df = pd.read_csv(io.StringIO(t))
        df = df[df["NORAD_CAT_ID"].isin(sc["NORAD_CAT_ID"])]
        df["ALT"] = df["SEMIMAJOR_AXIS"] - EARTH_R_KM  # mean altitude
        snaps[key] = df.groupby("NORAD_CAT_ID").agg(
            inc=("INCLINATION", "median"), alt=("ALT", "median"),
            ecc=("ECCENTRICITY", "median"), alt_sd=("ALT", "std"))

    k1, k2 = list(snaps)
    m = sc.set_index("NORAD_CAT_ID")[["SATNAME", "INTLDES", "LAUNCH", "DECAY"]].join(
        snaps[k1].add_suffix(f"_{k1}"), how="inner").join(snaps[k2].add_suffix(f"_{k2}"), how="inner")

    # Confirm the shell from the data instead of hard-coding it.
    inc_pk = peak(m[f"inc_{k1}"].to_numpy(), 52.5, 53.6, 0.05)
    alt_pk = peak(m[f"alt_{k1}"].to_numpy(), 500, 600, 2.0)
    log.info("data: inclination peak %.3f deg, mean-altitude peak %.1f km (%s snapshot)",
             inc_pk, alt_pk, k1)
    log.info("data: %s altitude quantiles (5/25/50/75/95%%): %s", k1,
             np.round(m[f"alt_{k1}"].quantile([.05, .25, .5, .75, .95]).to_numpy(), 1).tolist())
    if not (args.alt_min <= alt_pk <= args.alt_max) or abs(inc_pk - 53.0) > 0.3:
        log.warning("data peak (%.2f deg, %.1f km) is outside the requested shell; check the band",
                    inc_pk, alt_pk)

    ok = pd.Series(True, index=m.index)
    for k in (k1, k2):
        ok &= (m[f"inc_{k}"] - inc_pk).abs() <= args.inc_tol
        ok &= m[f"alt_{k}"].between(args.alt_min, args.alt_max)
        ok &= m[f"ecc_{k}"] <= args.ecc_max
    ok &= (m[f"alt_{k2}"] - m[f"alt_{k1}"]).abs() <= args.max_alt_change
    pool = m[ok].copy()
    log.info("candidates passing shell/stability filters: %d of %d", len(pool), len(m))

    # Spread picks across launches: round-robin, most stable first within each launch.
    pool["launch_id"] = pool["INTLDES"].str[:8]
    pool["score"] = (pool[f"alt_{k2}"] - pool[f"alt_{k1}"]).abs() + \
        (pool[f"alt_{k1}"] - alt_pk).abs() * 0.1
    pool = pool.sort_values(["launch_id", "score"])
    groups = {k: list(g.index) for k, g in pool.groupby("launch_id")}
    picks = []
    while len(picks) < args.n and any(groups.values()):
        for k in sorted(groups):
            if groups[k] and len(picks) < args.n:
                picks.append(groups[k].pop(0))
    sel = pool.loc[picks].reset_index()
    sel["reason"] = sel.apply(lambda r: (
        f"inc {r[f'inc_{k1}']:.2f}~{inc_pk:.2f}+-{args.inc_tol}; "
        f"alt {r[f'alt_{k1}']:.0f}/{r[f'alt_{k2}']:.0f} km in [{args.alt_min},{args.alt_max}] "
        f"({k1}/{k2}); ecc<={args.ecc_max}; launch {r['launch_id']}"), axis=1)
    sel = sel.drop(columns=["score"])
    sel.to_csv(OUT / "selected.csv", index=False)
    log.info("selected %d satellites from %d launches -> %s",
             len(sel), sel["launch_id"].nunique(), OUT / "selected.csv")
    return sel


# ----------------------------------------------------------------- download
def history_path(ids: list[int], start: str, end: str) -> str:
    idlist = ",".join(str(i) for i in ids)
    return (f"class/gp_history/NORAD_CAT_ID/{idlist}/EPOCH/{start}--{end}"
            "/orderby/NORAD_CAT_ID%20asc,EPOCH%20asc/format/csv")


def download(st: SpaceTrack, args) -> None:
    sel_path = OUT / "selected.csv"
    if sel_path.exists():
        ids = sorted(pd.read_csv(sel_path)["NORAD_CAT_ID"].astype(int).tolist())
    elif args.dry_run:
        ids = list(range(args.n))  # placeholder to show the plan
        print(f"[dry-run] no selected.csv yet; showing plan for {args.n} placeholder IDs")
    else:
        sys.exit("Run --select-only first (no data/starlink/selected.csv).")
    batches = [ids[i:i + args.batch] for i in range(0, len(ids), args.batch)]
    # range is inclusive; stop at midnight after --end
    end = (pd.Timestamp(args.end) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    todo = []
    for b in batches:
        f = RAW / f"gp_history_{b[0]}_{b[-1]}_{len(b)}.csv.gz"
        if f.exists():
            log.info("skip (already fetched): %s", f.name)
        else:
            todo.append((b, f))
    log.info("%d batches of <= %d IDs, %d to fetch", len(batches), args.batch, len(todo))
    for i, (b, f) in enumerate(todo, 1):
        text = st.get(history_path(b, args.start, end))
        if text is None:
            continue
        RAW.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_bytes(gzip.compress(text.encode()))
        tmp.rename(f)
        log.info("batch %d/%d saved %s", i, len(todo), f.name)
    if not args.dry_run:
        combine()


def combine() -> None:
    files = sorted(RAW.glob("gp_history_*.csv.gz"))
    if not files:
        log.warning("no batch files to combine")
        return
    frames = [pd.read_csv(f, usecols=lambda c: c in KEEP_COLS, low_memory=False) for f in files]
    df = pd.concat(frames, ignore_index=True)
    df["NORAD_CAT_ID"] = df["NORAD_CAT_ID"].astype("int32")
    df["EPOCH"] = pd.to_datetime(df["EPOCH"])
    df["CREATION_DATE"] = pd.to_datetime(df["CREATION_DATE"], errors="coerce")
    for c in FLOAT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n0 = len(df)
    df = df.drop_duplicates(subset=["GP_ID"] if "GP_ID" in df else None)
    df = df.sort_values(["NORAD_CAT_ID", "EPOCH"]).reset_index(drop=True)
    out = OUT / "gp_history.parquet"
    df.to_parquet(out, index=False)
    log.info("combined %d files: %d rows (%d duplicates dropped), %d satellites, %s to %s -> %s (%.1f MB)",
             len(files), len(df), n0 - len(df), df["NORAD_CAT_ID"].nunique(),
             df["EPOCH"].min(), df["EPOCH"].max(), out, out.stat().st_size / 1e6)


# ----------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--select-only", action="store_true", help="only build selected.csv")
    g.add_argument("--download", action="store_true", help="only download/combine (needs selected.csv)")
    g.add_argument("--combine-only", action="store_true", help="rebuild parquet from raw batches")
    p.add_argument("--dry-run", action="store_true", help="print planned requests; no network")
    p.add_argument("--n", type=int, default=150, help="satellites to pick")
    p.add_argument("--batch", type=int, default=10, help="NORAD IDs per gp_history request")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--alt-min", type=float, default=540.0)
    p.add_argument("--alt-max", type=float, default=560.0)
    p.add_argument("--inc-tol", type=float, default=0.1, help="deg around the data peak")
    p.add_argument("--ecc-max", type=float, default=0.002)
    p.add_argument("--max-alt-change", type=float, default=5.0, help="km between snapshots")
    p.add_argument("--min-decay", default="2024-06-30", help="drop objects decayed before this")
    args = p.parse_args()

    setup_logging()
    if args.combine_only:
        combine()
        return
    st = SpaceTrack(args.dry_run)
    log.info("start: %s", " ".join(sys.argv[1:]) or "(select + download)")
    st.login()
    try:
        if not args.download:
            select(st, args)
        if not args.select_only:
            download(st, args)
    finally:
        st.logout()
    if args.dry_run:
        n_batches = math.ceil(args.n / args.batch)
        print(f"[dry-run] estimate: 1 login + 1 satcat + {len(SNAPSHOTS)} snapshots + "
              f"{n_batches} gp_history batches + 1 logout = {4 + len(SNAPSHOTS) + n_batches - 1} requests")


if __name__ == "__main__":
    main()
