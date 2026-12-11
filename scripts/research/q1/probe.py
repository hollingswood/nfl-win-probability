"""1Q totals probe (2026-12-11, Tyler's 1Q-unders question).

  python scripts/research/q1/probe.py live        # upcoming games (next 8 days): totals_q1 per event, 1 credit each
  python scripts/research/q1/probe.py historical  # ONE historical event call (2024 wk 10 Sunday) to see if the
                                                  #   historical endpoint carries totals_q1 (10 credits + 1 for events)
Raw responses -> history/q1/probe_<kind>_<UTC>.json.gz. Uses odds._get so credits are logged like every other call.
"""
from __future__ import annotations

import gzip
import json
import sys
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from nflpred import odds  # noqa: E402

HIST = Path(__file__).resolve().parents[3] / "history"
BASE = "https://api.the-odds-api.com/v4"


def key():
    import os
    k = os.environ.get("ODDS_API_KEY")
    if not k:
        raise SystemExit("ODDS_API_KEY not set")
    return k


def save(kind, data):
    out = HIST / "q1"; out.mkdir(parents=True, exist_ok=True)
    p = out / f"probe_{kind}_{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H%M')}.json.gz"
    with gzip.open(p, "wt") as f:
        f.write(json.dumps(data))
    odds._write_credits(HIST)
    print("saved", p, "credits", odds.CREDITS)


def live():
    k = key(); now = datetime.now(timezone.utc)
    evs = odds._get({"apiKey": k}, 20, f"{BASE}/sports/americanfootball_nfl/events")
    out = []
    for e in evs:
        t = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
        if now < t <= now + timedelta(days=8):
            r = odds._get({"apiKey": k, "regions": "us", "markets": "totals_q1,totals", "oddsFormat": "american",
                           "includeLinks": "true"}, 20,
                          f"{BASE}/sports/americanfootball_nfl/events/{urllib.parse.quote(e['id'])}/odds")
            out.append({"event": e, "fetched_at": now.isoformat(timespec="minutes"), "response": r})
    save("live", out)
    for x in out:
        r = x["response"]
        books = {b["key"]: [(o.get("name"), o.get("point"), o.get("price")) for m in b["markets"] if m["key"] == "totals_q1"
                            for o in m["outcomes"]] for b in r.get("bookmakers", [])}
        print(r.get("away_team"), "@", r.get("home_team"), {b: v for b, v in books.items() if v})


def historical():
    k = key()
    at = "2024-11-10T16:00:00Z"
    evs = odds._get({"apiKey": k, "date": at}, 20, f"{BASE}/historical/sports/americanfootball_nfl/events")
    e = next(x for x in evs["data"] if x["commence_time"].startswith("2024-11-10T18"))
    r = odds._get({"apiKey": k, "date": at, "regions": "us", "markets": "totals_q1", "oddsFormat": "american"}, 20,
                  f"{BASE}/historical/sports/americanfootball_nfl/events/{e['id']}/odds")
    save("historical", {"event": e, "response": r})
    d = r.get("data", {})
    print(d.get("away_team"), "@", d.get("home_team"),
          {b["key"]: [(o.get("name"), o.get("point"), o.get("price")) for m in b["markets"] for o in m["outcomes"]]
           for b in d.get("bookmakers", [])})


if __name__ == "__main__":
    {"live": live, "historical": historical}[sys.argv[1]]()
