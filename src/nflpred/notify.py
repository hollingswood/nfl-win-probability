"""Phone alerts through ntfy (https://ntfy.sh): free app, no account.

Channels (any or all, as GitHub secrets): Pushover (PUSHOVER_USER + PUSHOVER_TOKEN), Telegram (TELEGRAM_BOT_TOKEN +
TELEGRAM_CHAT_ID), ntfy (NTFY_TOPIC). For ntfy: set NTFY_TOPIC to a long private topic name and subscribe to the same topic in the
ntfy app. Anyone who knows the topic can read it, so treat the name like a password.

* new_bets(pred)  -> one push per run listing every paper bet logged in that run
* python -m nflpred.notify "title" "message" [priority]  -> ad-hoc push (used for failed runs)
"""
from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

DASHBOARD = "https://hollingswood.github.io/nfl-win-probability/"
AZ = timezone(timedelta(hours=-7))  # America/Phoenix, no DST
TRACK_NAMES = {
    "bets": "Moneyline v1", "spread_bets": "Spread v1", "ml_v2_bets": "Moneyline v2", "ml_v3_bets": "Moneyline v3",
    "ml_v4_bets": "Moneyline v4", "night_west_bets": "Night west", "totals_wind_bets": "Wind under",
    "totals_early_under_bets": "Early-week under", "props_receptions_bets": "Receptions prop", "props_unders_bets": "Tuesday under", "props_news_bets": "Props + news",
    "aplus_ml_bets": "A+ moneyline", "aplus_spread_bets": "A+ spread", "aplus_totals_bets": "A+ total",
    "exchange_value_bets": "Exchange value", "preseason_prior_bets": "Preseason prior", "tuesday_move_bets": "Tuesday move", "cfb_ml_bets": "College ML", "cfb_shop_bets": "College shop vs sharp", "cfb_shop_v3_bets": "College shop, stricter overs (test)", "cfb_aplus_bets": "College A+", "qb_news_bets": "QB news (speed)", "cfb_body_clock_bets": "College body clock (unvalidated)", "cfb_picker_follow_bets": "Following Brandon Marcello", "q1_over_bets": "1Q over (line shop)", "cfb_cfp_bets": "College Football Playoff (paper)", "q1_under_model_bets": "1Q under (model, shadow)",
}
QUIET_TRACKS = {"props_unders_bets"}
SILENT_TRACKS = {"q1_over_bets", "q1_under_model_bets", "cfb_cfp_bets"}   # paper only, no phone/email alerts (Tyler, 2026-12-12)
# Email (2026-11-30, Tyler): these tracks' new picks also go out by email, one email per run. Needs GitHub secrets
# GMAIL_USER + GMAIL_APP_PASSWORD (a Gmail app password, sent through smtp.gmail.com) and EMAIL_TO (comma-separated).
# The address lives only in secrets: the repo is public.
EMAIL_TRACKS = {"bets", "spread_bets", "totals_wind_bets", "totals_early_under_bets"}   # + early-week unders (Tyler, 2026-12-27)
PRIORITY_TRACKS = {"qb_news_bets", "cfb_shop_bets", "cfb_aplus_bets", "preseason_prior_bets", "tuesday_move_bets", "aplus_ml_bets", "aplus_spread_bets", "aplus_totals_bets", "ml_v4_bets", "props_receptions_bets"}


def _post(url: str, data: bytes, headers: dict) -> bool:
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as r:
        return 200 <= r.status < 300


def channels() -> list[str]:
    """Configured push channels (GitHub secrets): ntfy (NTFY_TOPIC), Pushover (PUSHOVER_USER + PUSHOVER_TOKEN),
    Telegram (TELEGRAM_BOT_TOKEN + TELEGRAM_CHAT_ID). Every configured channel gets every alert."""
    e = os.environ
    return [c for c, ok in (("ntfy", e.get("NTFY_TOPIC")), ("pushover", e.get("PUSHOVER_USER") and e.get("PUSHOVER_TOKEN")),
                            ("telegram", e.get("TELEGRAM_BOT_TOKEN") and e.get("TELEGRAM_CHAT_ID"))) if ok]


def send(title: str, message: str, priority: int = 3, tags: list[str] | None = None,
         click: str = DASHBOARD, topic: str | None = None, actions: list[dict] | None = None) -> bool:
    """Push to every configured channel; True if at least one accepted it. Failures on one channel never block another."""
    e, ok = os.environ, False
    if topic or e.get("NTFY_TOPIC"):
        payload = {"topic": topic or e["NTFY_TOPIC"], "title": title, "message": message, "priority": priority,
                   "tags": tags or [], "click": click}
        if any(x.get("url") for x in (actions or [])):     # the same links in the text: buttons can be hidden (iPhone)
            payload["markdown"] = True
            payload["message"] = message + "\n\n" + " · ".join(f"[{x.get('label', 'Open')}]({x['url']})"
                                                                for x in actions if x.get("url"))
        if actions:
            payload["actions"] = actions[:3]
        try:
            ok |= _post("https://ntfy.sh/", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        except Exception as ex:
            print("ntfy failed:", ex)
    link = next((a for a in (actions or []) if a.get("url")), None)
    if e.get("PUSHOVER_USER") and e.get("PUSHOVER_TOKEN"):
        # Pushover has ONE link button (the first action: the bet slip); every action is also a tappable link in the
        # message (html=1), so 'I placed it' is never lost (2026-10-19: the slip button had pushed it out)
        import html as H
        links = " · ".join(f'<a href="{H.escape(a["url"], quote=True)}">{H.escape(a.get("label", "Open"))}</a>'
                           for a in (actions or []) if a.get("url"))
        body = H.escape(message)
        if links:
            body = body[:1024 - len(links) - 4] + "\n\n" + links
        form = {"token": e["PUSHOVER_TOKEN"], "user": e["PUSHOVER_USER"], "title": title[:250], "message": body[:1024],
                "html": 1, "priority": 1 if priority >= 4 else 0, "url": (link or {}).get("url", click),
                "url_title": (link or {}).get("label", "Dashboard")}
        try:
            ok |= _post("https://api.pushover.net/1/messages.json", urllib.parse.urlencode(form).encode(),
                        {"Content-Type": "application/x-www-form-urlencoded"})
        except Exception as ex:
            print("pushover failed:", ex)
    if e.get("TELEGRAM_BOT_TOKEN") and e.get("TELEGRAM_CHAT_ID"):
        buttons = [[{"text": a.get("label", "Open"), "url": a["url"]}] for a in (actions or [])[:3] if a.get("url")] or \
            [[{"text": "Dashboard", "url": click}]]
        body = {"chat_id": e["TELEGRAM_CHAT_ID"], "text": f"{title}\n\n{message}"[:4000], "disable_web_page_preview": True,
                "disable_notification": priority <= 2, "reply_markup": {"inline_keyboard": buttons}}
        try:
            ok |= _post(f"https://api.telegram.org/bot{e['TELEGRAM_BOT_TOKEN']}/sendMessage", json.dumps(body).encode(),
                        {"Content-Type": "application/json"})
        except Exception as ex:
            print("telegram failed:", ex)
    return bool(ok)


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def account_names() -> set | None:
    try:
        from pathlib import Path
        d = json.loads((Path(__file__).resolve().parents[2] / "my_books.json").read_text())
        return {_norm(x) for x in d.get("account_names", [])} or None
    except Exception:
        return None


def _kick(b: dict, pred: dict) -> str:
    k = b.get("kickoff_utc")
    if not k:
        g = next((g for g in pred.get("upcoming", []) if g.get("game_id") == b.get("game_id")), {})
        k = g.get("kickoff_utc")
    if not k:
        return ""
    t = datetime.fromisoformat(str(k).replace("Z", "+00:00")).astimezone(AZ)
    return t.strftime("%a %b %-d, %-I:%M%p").replace("AM", "am").replace("PM", "pm") + " AZ"


def is_college(key: str, b: dict) -> bool:
    return key.startswith("cfb_") or b.get("sport") == "cfb" or "NCAAF" in str(b.get("ticker", ""))


def matchup(b: dict, pred: dict) -> str:
    """'Away @ Home' for any track's bet (NFL abbreviations, college names, props' 'BAL@ATL')."""
    a, h = b.get("away_team") or b.get("away"), b.get("home_team") or b.get("home")
    if not (a and h):
        g = next((g for g in pred.get("upcoming", []) if g.get("game_id") == b.get("game_id")), None)
        if g:
            a, h = g.get("away_team"), g.get("home_team")
    if not (a and h) and "@" in str(b.get("opponent") or ""):
        a, h = str(b["opponent"]).split("@", 1)
    if not (a and h) and str(b.get("game_id", "")).count("_") >= 3:
        _, _, a, h = str(b["game_id"]).split("_")[:4]
    return f"{a} @ {h}" if a and h else ""


def grade_of(key: str, b: dict) -> str | None:
    g = b.get("grade_v2") or b.get("totals_grade") or b.get("grade")
    if g:
        return str(g)
    if key.startswith("cfb_") and b.get("edge") is not None and b.get("market") in ("spread", "total", "ml"):
        e = b["edge"]
        return "A+" if e >= 0.04 else "A" if e >= 0.02 else "B" if e >= 0 else "C"
    return None


def pick_of(key: str, b: dict) -> str:
    """'Over 69.5', 'WAS +3.5', 'LSU ML', 'Bijan Robinson Under 3.5' (no price, no book)."""
    if b.get("player"):
        return f"{b['player']} {str(b.get('side', '')).title()} {b.get('point')} {b.get('stat_label') or 'rec'}"
    side = str(b.get("side") or "")
    if side in ("over", "under"):
        return f"{side.title()} {b.get('point'):g}" if b.get("point") is not None else side.title()
    team = b.get("team") or side
    if b.get("market") in ("h2h", "ml") or key in ("bets", "ml_v2_bets", "ml_v3_bets", "ml_v4_bets", "aplus_ml_bets", "exchange_value_bets", "cfb_ml_bets", "kalshi_maker_bets") \
            or (b.get("point") is None and side in ("home", "away")):
        return f"{team} ML"
    if b.get("point") is not None:
        return f"{team} {b['point']:+g}"
    return str(team)


def alert(key: str, b: dict, pred: dict, also_keys: list[str] | None = None) -> tuple[str, str]:
    """(title, body) for one new paper bet: what to bet, which game and when, where, how good, how much."""
    price = b.get("price")
    px = f"{price:+d}" if isinstance(price, int) else str(price or "")
    sport = "College" if is_college(key, b) else "NFL"
    pick = pick_of(key, b)
    title = f"{sport} · {pick} {px}".strip()
    lines = [f"{matchup(b, pred)}{' · ' + _kick(b, pred) if _kick(b, pred) else ''}".strip(" ·"),
             f"Bet: {pick} at {px} on {b.get('book', '?')}"]
    gr, extra = grade_of(key, b), []
    if gr:
        extra.append(f"Grade {gr}")
    if b.get("edge") is not None:
        e = b["edge"]
        extra.append(f"edge {e:+.1%}" if e >= 0 else f"price value {e:+.1%} (this rule bets regardless)")
    if b.get("kelly_pct") is not None:
        extra.append(f"stake {b['kelly_pct']:g}% of bankroll")
    elif b.get("units") is not None:
        extra.append(f"stake {b['units']:g} unit{'' if b['units'] == 1 else 's'}")
    if extra:
        lines.append(" · ".join(extra))
    if b.get("why"):
        lines.append(str(b["why"]))
    g = next((g for g in pred.get("upcoming", []) if g.get("game_id") and g.get("game_id") == b.get("game_id")), {})
    for h in g.get("heads_up") or []:   # heads_up.py: QB reported out, books split
        lines.append(f"⚠ {h['text']}")
    names = [TRACK_NAMES.get(k, k) for k in (also_keys or [key])]
    lines.append(f"Track{'s' if len(names) > 1 else ''}: {', '.join(dict.fromkeys(names))} (paper, not yet validated)")
    return title, "\n".join(l for l in lines if l)


def bet_line(key: str, b: dict, pred: dict) -> str:
    price = b.get("price")
    px = f"{price:+d}" if isinstance(price, int) else str(price)
    what = b.get("team") or b.get("side", "")
    if b.get("market") in ("h2h", "ml"):
        what += " ML"
    elif b.get("point") is not None:
        pt = b["point"]
        what += f" {pt:+g}" if b.get("market") == "spread" else f" {pt:g}"
    if key in ("bets", "ml_v2_bets", "ml_v3_bets", "ml_v4_bets", "aplus_ml_bets", "night_west_bets") and "ML" not in what:
        what = f"{what} ML" if key != "night_west_bets" else what
    parts = [f"{TRACK_NAMES.get(key, key)}: {what} {px} @ {b.get('book', '?')}"]
    if b.get("edge") is not None:
        parts.append(f"edge {b['edge']:+.1%}")
    if b.get("kelly_pct") is not None:
        parts.append(f"stake {b['kelly_pct']:g}% of bankroll")
    elif b.get("units") is not None:
        parts.append(f"{b['units']:g}u")
    if key == "qb_news_bets" and b.get("why"):
        parts.append(b["why"])
    mu = matchup(b, pred)
    if mu:
        parts.append(mu)
    kk = _kick(b, pred)
    if kk:
        parts.append(kk)
    return " · ".join(parts)


def is_bet_block(key: str) -> bool:
    """Paper-track blocks in predictions.json: '<track>_bets', plus 'bets' = Moneyline v1 (its key predates the
    naming; until 2026-11-07 every '_bets' filter skipped it: no v1 phone alerts, no I placed it / slip links)."""
    return key == "bets" or key.endswith("_bets")


def collect(pred: dict) -> list[tuple[str, dict]]:
    out = []
    for key, block in pred.items():
        if is_bet_block(key) and key not in SILENT_TRACKS and isinstance(block, dict):
            for b in block.get("new") or []:
                out.append((key, b))
    return out


def new_ids(pred: dict) -> set:
    return {b.get("id") for _, b in collect(pred)}


def _dec(price) -> float:
    try:
        p = float(price)
    except (TypeError, ValueError):
        return 0.0
    return 1 + (p / 100 if p > 0 else 100 / -p) if p else 0.0


def group_same_bet(items: list[tuple[str, dict]]) -> list[tuple[str, dict, list[str]]]:
    """One alert per real-world bet: tracks that picked the same game, market and side in this run are merged
    (the best price is shown; the alert lists every track)."""
    from .placed import bet_key
    groups: dict = {}
    for k, b in items:
        gk = bet_key(b) or ("id", b.get("id"))
        groups.setdefault(gk, []).append((k, b))
    out = []
    for g in groups.values():
        k, b = max(g, key=lambda kb: (_dec(kb[1].get("price")), kb[0] in PRIORITY_TRACKS))
        out.append((k, b, [k] + [x for x, _ in g if x != k]))
    return out


from . import betslip  # noqa: E402


def send_bet(k: str, b: dict, keys: list[str], pred: dict, accts=None, prefix: str = "") -> bool:
    """One alert for one bet: tapping it opens the bet at the book; buttons Bet at <book> · I placed it · Dashboard
    (also as links in the text, for apps that hide or limit buttons)."""
    from .placed import log_url
    hot = any(x in PRIORITY_TRACKS for x in keys)
    title, body = alert(k, b, pred, keys)
    if accts is not None and _norm(b.get("book", "")) not in accts:
        body += "\n(no account at this book)"
    slip = betslip.for_bet(b, pred, college=is_college(k, b))
    acts = [{"action": "view", "label": "I placed it", "url": log_url(b)},
            {"action": "view", "label": "Dashboard", "url": DASHBOARD}]
    how = ""
    if slip:   # main button: the bet on the book's slip (enter the stake); tapping the alert opens it too
        acts = [{"action": "view", "label": betslip.label(slip), "url": slip["url"]}] + acts
        how = ("\nTap to open it on the " + slip["short"] + " bet slip; enter your stake and check the price. "
               "Then tap I placed it to log it."
               if slip["kind"] == "slip" else f"\nOpens {slip['short']} on this game ({slip['note'] or 'no bet-slip link from this book'}); "
               "pick the bet there, then tap I placed it to log it.")
    return send(prefix + title, f"{body}{how}\n\nPrices move within hours. Not financial advice.",
              priority=4 if hot else 3, tags=["football"], click=slip["url"] if slip else DASHBOARD,
              actions=acts)


def email_configured() -> bool:
    e = os.environ
    return bool(e.get("GMAIL_USER") and e.get("GMAIL_APP_PASSWORD") and e.get("EMAIL_TO"))


def send_email(subject: str, html: str, text: str) -> bool:
    """Send through Gmail SMTP (app password). False (never raises) when not configured or on failure."""
    if not email_configured():
        return False
    import smtplib
    import ssl
    from email.message import EmailMessage
    e = os.environ
    msg = EmailMessage()
    msg["Subject"], msg["From"] = subject, f"NFL picks <{e['GMAIL_USER']}>"
    msg["To"] = ", ".join(x.strip() for x in e["EMAIL_TO"].split(",") if x.strip())
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=20) as smtp:
            smtp.login(e["GMAIL_USER"], e["GMAIL_APP_PASSWORD"])
            smtp.send_message(msg)
        return True
    except Exception as ex:
        print("email failed:", type(ex).__name__, ex)
        return False


def email_bets(items: list[tuple[str, dict]], pred: dict, prefix: str = "") -> bool:
    """One email listing every new pick from EMAIL_TRACKS in this run: pick, price, book, game, kickoff (AZ), edge,
    plus the bet-slip link and the I placed it link."""
    import html as H
    from .placed import log_url
    rows = [(k, b) for k, b in items if k in EMAIL_TRACKS]
    if not rows or not email_configured():
        return False
    trs, txt = [], []
    for k, b in rows:
        price = b.get("price")
        px = f"{price:+d}" if isinstance(price, int) else str(price or "")
        pick, mu, kick = pick_of(k, b), matchup(b, pred), _kick(b, pred)
        slip = betslip.for_bet(b, pred, college=is_college(k, b))
        links = ([f'<a href="{H.escape(slip["url"])}">{H.escape(betslip.label(slip))}</a>'] if slip else []) + \
                [f'<a href="{H.escape(log_url(b))}">I placed it</a>']
        edge = f"{b['edge']:+.1%}" if b.get("edge") is not None else ""
        trs.append("<tr>" + "".join(f'<td style="padding:6px 10px;border-bottom:1px solid #ddd">{c}</td>' for c in (
            H.escape(TRACK_NAMES.get(k, k)), f"<b>{H.escape(pick)} {H.escape(px)}</b>", H.escape(b.get("book", "")),
            H.escape(mu), H.escape(kick), edge, " · ".join(links))) + "</tr>")
        txt.append(f"{TRACK_NAMES.get(k, k)}: {pick} {px} at {b.get('book', '?')} · {mu} · {kick}"
                   + (f" · edge {edge}" if edge else "") + (f"\n  Bet: {slip['url']}" if slip else "")
                   + f"\n  I placed it: {log_url(b)}")
    head = "".join(f'<th style="text-align:left;padding:6px 10px;border-bottom:2px solid #333">{h}</th>'
                   for h in ("Track", "Pick", "Book", "Game", "Kickoff", "Edge", "Links"))
    note = "Paper tracks, not yet validated. Prices move within hours; check the price before you bet. Not financial advice."
    html = (f'<div style="font-family:Arial,sans-serif;font-size:14px"><p>{len(rows)} new pick{"s" if len(rows) > 1 else ""}:</p>'
            f'<table style="border-collapse:collapse">{head}{"".join(trs)}</table>'
            f'<p><a href="{DASHBOARD}">Dashboard</a></p><p style="color:#666;font-size:12px">{note}</p></div>')
    names = ", ".join(dict.fromkeys(TRACK_NAMES.get(k, k) for k, _ in rows))
    subj = f"{prefix}NFL picks: {len(rows)} new ({names})"
    ok = send_email(subj, html, "\n".join(txt) + f"\n\nDashboard: {DASHBOARD}\n{note}")
    print(f"email: {'sent' if ok else 'NOT sent'} {len(rows)} pick(s)")
    return ok


def new_bets(pred: dict, exclude_ids: set | None = None, max_single: int = 5) -> bool:
    """exclude_ids: 'new' bets already present before this run (blocks a watch run did not refresh).
    Up to `max_single` bets: one push each with an "I placed it" button (pre-filled log form).
    More than that: one combined push; log bets from the dashboard."""
    from .placed import log_url
    items = [(k, b) for k, b in collect(pred) if b.get("id") not in (exclude_ids or set())]
    try:
        email_bets(items, pred)
    except Exception as ex:   # email never blocks the phone alerts
        print("email failed:", ex)
    quiet = [(k, b) for k, b in items if k in QUIET_TRACKS]
    items = [(k, b) for k, b in items if k not in QUIET_TRACKS]
    if quiet:  # blind every-player tracks: one summary push, not one per bet
        n = {}
        for k, _ in quiet:
            n[k] = n.get(k, 0) + 1
        send("New paper bets (summary)", "\n".join(f"{TRACK_NAMES.get(k, k)}: {c} paper bets" for k, c in n.items())
             + "\n\nList on the dashboard (Paper bets). Paper track, not yet validated. Not financial advice.", priority=2, tags=["football"])
    if not items:
        return bool(quiet)
    items = group_same_bet(items)
    accts = account_names()
    note = "Paper track, not yet validated. Not financial advice."
    sent = 0
    if len(items) <= max_single:
        for k, b, keys in items:
            ok = send_bet(k, b, keys, pred, accts)
            sent += bool(ok)
    else:
        hot = any(x in PRIORITY_TRACKS for _, _, keys in items for x in keys)
        lines = [bet_line(k, b, pred) + (f" (also {', '.join(TRACK_NAMES.get(x, x) for x in keys if x != k)})" if len(keys) > 1 else "")
                 for k, b, keys in items]
        ok = send(f"{len(items)} new paper bets",
                  "\n".join(lines) + f"\n\nLog the ones you place from the dashboard (Log bet links). {note}",
                  priority=4 if hot else 3, tags=["football"])
        sent += bool(ok)
    print(f"notify: {'sent' if sent else 'not sent (no channel configured or all failed)'} {len(items)} bet(s) via {channels()}")
    return bool(sent)


if __name__ == "__main__" and sys.argv[1:2] == ["--sample-email"]:
    # TEST email with the currently open picks of the emailed tracks (workflow 'Test phone alert')
    from pathlib import Path
    pred = json.loads((Path(__file__).resolve().parents[2] / "output" / "predictions.json").read_text())
    items = [(k, b) for k in EMAIL_TRACKS for b in ((pred.get(k) or {}).get("open") or [])][:6]
    if not email_configured():
        print("email not configured: add GMAIL_USER, GMAIL_APP_PASSWORD and EMAIL_TO as GitHub secrets")
        sys.exit(1)
    ok = email_bets(items, pred, prefix="TEST · ") if items else send_email(
        "TEST · NFL picks email works", "<p>Email alerts work. No open Moneyline v1, Spread v1 or Wind under picks right now.</p>",
        "Email alerts work. No open Moneyline v1, Spread v1 or Wind under picks right now.")
    sys.exit(0 if ok else 1)
if __name__ == "__main__" and sys.argv[1:2] == ["--sample-bet"]:
    # real alert for a currently open paper bet, marked TEST (workflow 'Test phone alert')
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    pred = json.loads((root / "output" / "predictions.json").read_text())
    cands = [(k, b) for k, v in pred.items() if is_bet_block(k) and isinstance(v, dict) for b in (v.get("open") or [])
             if not b.get("player") and b.get("game_id")]
    pick = next(((k, b) for k, b in cands if (betslip.for_bet(b, pred) or {}).get("kind") == "slip"), cands[0] if cands else None)
    ok = bool(pick) and send_bet(pick[0], pick[1], [pick[0]], pred, None, prefix="TEST · ")
    print("sample bet alert", "sent" if ok else "NOT sent", pick[1].get("id") if pick else "(no open bet)", "via", channels())
    sys.exit(0 if ok else 1)
if __name__ == "__main__":
    a = sys.argv[1:]
    ok = send(a[0] if a else "NFL predictor", a[1] if len(a) > 1 else "test", int(a[2]) if len(a) > 2 else 3,
              tags=["warning"] if len(a) > 2 and int(a[2]) >= 4 else ["football"])
    print(f"channels configured: {channels() or 'none'}; " + ("sent" if ok else "NOT sent"))
    sys.exit(0 if ok or "--soft" in a else 1)
