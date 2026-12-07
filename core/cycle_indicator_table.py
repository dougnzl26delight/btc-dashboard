"""Cross-cycle INDICATOR tables (Dave 2026-12-07: "add the indicator tables to the
dashboard"). Two tables, rendered on the Today and Research tabs by
btc_prediction_dashboard._render_cycle_indicators:

  TOPS    - each classic top indicator's bull-market peak at the 2013 / 2017 / 2021 /
            2025 tops against its usual sell line, plus the halving clock.
  BOTTOMS - each classic bottom pattern at the 2015 / 2018 / 2022 lows vs this cycle's
            lowest close so far and today, with a computed "still holds?" verdict.

Top/low DATES are the cycle timing table's (core.cycle_timing_table.HIST anchors; this
cycle via cycle_timing_table.c5_top_and_low on the same daily closes), so the two panels
always name the same top and low. Indicator VALUES come from CoinMetrics community daily
data (PriceUSD, MVRV, market cap, issuance): free and back to 2010. Yahoo starts in Sep
2014, too late for the 471-day and 200-week averages at the 2015 low. Hash rate comes
from blockchain.info raw daily values against their 365-day peak, the method used by
core/btc_clemente_alden.hashrate_drawdown.

Raises if CoinMetrics fails, so precompute keeps the last good table (data_health then
flags it STALE) instead of storing an error. Output is pure Python. No "~" in any
string: a pair of them renders as strikethrough.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

CM_URL = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
CM_METRICS = "PriceUSD,CapMVRVCur,CapMrktCurUSD,IssTotUSD"
HASH_URL = "https://api.blockchain.info/charts/hash-rate"
UA = {"User-Agent": "btcdelight-precompute"}

# Classic top indicators and their usual sell lines (the dashboard's dials use the
# same bands). Order = row order.
TOP_ROWS = [
    ("pi_top", "Pi Cycle Top (111-day MA crosses 2× the 350-day MA)", 1.0, None),
    ("mvrv", "MVRV peak (top zone 3.7+)", 3.7, "{:.2f}"),
    ("nupl", "NUPL peak (euphoria 0.75+)", 0.75, "{:.3f}"),
    ("puell", "Puell multiple peak (top zone 4+)", 4.0, "{:.2f}"),
    ("mayer", "Mayer multiple peak (top zone 2.4+)", 2.4, "{:.2f}"),
    ("ma2y", "2-year MA multiple peak (top band 5+)", 5.0, "{:.2f}"),
]
HASH_LOOKBACK_D = 120     # "in the 4 months before the low"


def _fd(d: date) -> str:
    return f"{d.day} {d:%b %Y}"


def _fm(d: date) -> str:
    return f"{d:%b %Y}"


def _num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace("-", "−")


def _pct(x: float, nd: int = 0) -> str:
    return f"{x:+.{nd}f}%".replace("-", "−").replace("+", "")


def _rel(days: int, anchor: str) -> str:
    """Signed day gap vs an anchor -> 'on the low day' / '12 days after the low' /
    '3 months before the top'."""
    if days == 0:
        return f"on the {anchor} day"
    n = abs(days)
    span = f"{n} day{'s' if n != 1 else ''}" if n < 45 else f"{round(n / 30.4)} months"
    return f"{span} {'after' if days > 0 else 'before'} the {anchor}"


def _cm_frame():
    import pandas as pd
    import requests
    r = requests.get(CM_URL, params={"assets": "btc", "metrics": CM_METRICS, "frequency": "1d",
                                     "start_time": "2010-07-18", "page_size": 10000},
                     headers=UA, timeout=60)
    r.raise_for_status()
    js = r.json()
    if js.get("next_page_token") or js.get("next_page_url"):
        raise RuntimeError("CoinMetrics response is paged: history incomplete")
    df = pd.DataFrame(js.get("data") or [])
    if len(df) < 5000:
        raise RuntimeError(f"CoinMetrics returned only {len(df)} rows")
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    df = (df.set_index("time").drop(columns=["asset"], errors="ignore")
            .apply(pd.to_numeric, errors="coerce").sort_index())
    return df[df["PriceUSD"].notna()]


def _hash_drawdown():
    """7-day average hash rate vs its 365-day peak, blockchain.info daily data. None on failure.

    Smoothed on purpose: single-day hash-rate figures are estimates from block timing, and
    against a 365-day peak of those noisy values 17% of all days since 2014 read 25%+ "down"
    (85 days of the 2023-25 bull), and 97% of days have such a reading somewhere in the
    prior 4 months. The 7-day average is 25%+ down on 3% of days."""
    try:
        import pandas as pd
        import requests
        r = requests.get(HASH_URL, params={"timespan": "all", "format": "json", "sampled": "false"},
                         headers=UA, timeout=60)
        r.raise_for_status()
        v = pd.DataFrame(r.json().get("values") or [])
        if len(v) < 3000:
            return None
        s = (pd.Series(pd.to_numeric(v["y"], errors="coerce").values,
                       index=pd.to_datetime(v["x"], unit="s").dt.normalize())
             .sort_index().dropna())
        s = s[~s.index.duplicated(keep="last")].rolling(7).mean()
        return (s / s.rolling(365, min_periods=30).max() - 1) * 100
    except Exception:
        return None


def _series(df) -> dict:
    p, mv, mc, iss = df["PriceUSD"], df["CapMVRVCur"], df["CapMrktCurUSD"], df["IssTotUSD"]
    rc = mc / mv                                   # realized cap (CapRealUSD is paywalled)
    wk = p.resample("W-SUN").last()                # the unfinished week is never reindexed in
    w200 = wk.rolling(200).mean().reindex(p.index, method="ffill")
    d = wk.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    return {
        "price": p, "mvrv": mv, "nupl": 1 - 1 / mv,
        "mayer": p / p.rolling(200).mean(),
        "ma2y": p / p.rolling(730).mean(),
        "vs200w": (p / w200 - 1) * 100,
        "pi_bot": p.rolling(150).mean() / (0.745 * p.rolling(471).mean()),
        "pi_top": p.rolling(111).mean() / (2 * p.rolling(350).mean()),
        "puell": iss / iss.rolling(365).mean(),
        "rcap_dd": (rc / rc.cummax() - 1) * 100,
        "rsiw": (100 - 100 / (1 + up / dn)).reindex(p.index, method="ffill"),
    }


def _at(s, d: date):
    import pandas as pd
    w = s.loc[:pd.Timestamp(d)].dropna()
    return float(w.iloc[-1]) if len(w) else None


def _ext(s, a: date, b: date, fn: str):
    """(value, date) of the min/max of s within [a, b]; (None, None) if empty."""
    import pandas as pd
    w = s.loc[pd.Timestamp(a):pd.Timestamp(b)].dropna()
    if not len(w):
        return None, None
    i = w.idxmin() if fn == "min" else w.idxmax()
    return float(w[i]), i.date()


def _range_verdict(cur, past, fmt, lower_is_bottom=True):
    """Holds if this cycle's value is at least as extreme as the mildest past low."""
    lo, hi = min(past), max(past)
    rng = f"{fmt(lo)} to {fmt(hi)}"
    if (cur <= hi) if lower_is_bottom else (cur >= lo):
        extra = "beyond every past low" if (cur < lo if lower_is_bottom else cur > hi) else "inside the past lows"
        return "holds", f"Yes: {extra} ({rng})"
    return "not_yet", f"Not yet: past lows were {rng}"


def cycle_indicator_table() -> dict:
    from core.bottom_status import _daily_closes
    from core.cycle_timing_table import C5_HALVING, HIST, c5_top_and_low

    S = _series(_cm_frame())
    last = S["price"].index[-1].date()
    today = datetime.now(timezone.utc).date()

    # ---- anchors: the timing table's dates ----
    past = [{"halving": date.fromisoformat(hv), "top": date.fromisoformat(td), "top_close": tp,
             "low": date.fromisoformat(bd), "low_close": bp, "next": date.fromisoformat(nh)}
            for _lab, hv, td, tp, bd, bp, nh in HIST]
    closes, _filled = _daily_closes()
    ctd, ctp, cbd, cbp = c5_top_and_low(closes)
    cur = {"halving": date.fromisoformat(C5_HALVING), "top": date.fromisoformat(ctd),
           "top_close": ctp, "low": date.fromisoformat(cbd), "low_close": cbp}
    latest_d, latest_c = closes[-1]

    # ================= TOPS =================
    # Bull market = previous low -> this top + 30 days. The first bull starts at the
    # 2011 low (lowest CoinMetrics close between mid-2011 and the 2012 halving).
    p = S["price"]
    first_low = p.loc["2011-06-01":str(past[0]["halving"])].idxmin().date()
    bull_starts = [first_low] + [c["low"] for c in past]
    tops = past + [cur]
    top_cols = [f"{t['top'].year} top" for t in tops]
    top_rows, fired_counts = [], [0] * len(tops)
    for key, label, thr, fmt in TOP_ROWS:
        cells, fired = [], []
        for i, t in enumerate(tops):
            a, b = bull_starts[i], t["top"] + timedelta(days=30)
            if key == "pi_top":
                w = S["pi_top"].loc[str(a):str(b)].dropna()
                on = w >= thr
                starts = [i.date() for i in w.index[on & ~on.shift(1, fill_value=False)]]
                if starts:   # report the cross nearest the top (2013 and 2021 each crossed twice/early)
                    fd = min(starts, key=lambda x: abs((x - t["top"]).days))
                    cells.append(f"✓ fired {_fd(fd)}, {_rel((fd - t['top']).days, 'top')}")
                    fired.append(True)
                else:
                    cells.append(f"✗ never (closest {_num(float(w.max()))} of a cross)")
                    fired.append(False)
            else:
                v, vd = _ext(S[key], a, b, "max")
                ok = v is not None and v >= thr
                cells.append(f"{'✓' if ok else '✗'} {fmt.format(v)} · {_fm(vd)}" if v is not None else "—")
                fired.append(ok)
        for i, ok in enumerate(fired):
            fired_counts[i] += int(ok)
        top_rows.append({"label": label, "cells": cells,
                         "status": "holds" if fired[-1] else "broken",
                         "verdict": (f"Yes, it fired" if fired[-1] else
                                     f"No: {'never crossed' if key == 'pi_top' else 'peaked below the line'}")})
    # Halving clock: days halving -> top
    h2p = [(t["top"] - t["halving"]).days for t in tops]
    lo2, hi2 = min(h2p[1:-1]), max(h2p[1:-1])        # the last two complete cycles
    on_time = lo2 <= h2p[-1] <= hi2
    top_rows.append({"label": "Halving clock (days from halving to top)",
                     "cells": [f"{n} days" for n in h2p],
                     "status": "holds" if on_time else "broken",
                     "verdict": (f"Yes: on schedule ({lo2} and {hi2} in the last two cycles)" if on_time
                                 else f"No: last two cycles were {lo2} and {hi2}")})

    # ================= BOTTOMS =================
    lows = past                                       # the 2015 / 2018 / 2022 lows
    bot_cols = [f"{c['low'].year} low" for c in lows] + ["This cycle's low so far", "Now"]
    bot_col_dates = [_fd(c["low"]) for c in lows] + [_fd(cur["low"]), f"{_fd(last)} close"]

    def bear_end(c):
        return min(c["low"] + timedelta(days=90), c["next"])

    cheap, slow = [], []

    # 1. MVRV at the low
    v = [_at(S["mvrv"], c["low"]) for c in lows]
    cl, nw = _at(S["mvrv"], cur["low"]), _at(S["mvrv"], last)
    seq = v + [cl]
    rising = all(x < y for x, y in zip(seq, seq[1:]))
    if cl < 1:
        st, vt = "holds", "Yes: under 1, like every past low" + ("; each low higher than the last" if rising else "")
    else:
        st, vt = "not_yet", "Not yet: every past low was under 1"
    cheap.append({"label": "MVRV at the low (price ÷ average cost of all coins)",
                  "cells": [_num(x) for x in v] + [_num(cl), _num(nw)], "status": st, "verdict": vt})

    # 2. 2-year MA multiple / 3. Mayer multiple at the low
    for key, label in (("ma2y", "2-year MA multiple at the low"),
                       ("mayer", "Mayer multiple at the low (price ÷ 200-day average)")):
        v = [_at(S[key], c["low"]) for c in lows]
        cl, nw = _at(S[key], cur["low"]), _at(S[key], last)
        st, vt = _range_verdict(cl, v, _num)
        cheap.append({"label": label, "cells": [_num(x) for x in v] + [_num(cl), _num(nw)],
                      "status": st, "verdict": vt})

    # 4. Weekly RSI, lowest of the bear
    v = [_ext(S["rsiw"], c["top"], bear_end(c), "min")[0] for c in lows]
    cl, _ = _ext(S["rsiw"], cur["top"], last, "min")
    nw = _at(S["rsiw"], last)
    st, vt = _range_verdict(cl, v, lambda x: _num(x, 0))
    cheap.append({"label": "Weekly RSI (14), lowest of the bear",
                  "cells": [_num(x, 0) for x in v] + [_num(cl, 0) + " (so far)", _num(nw, 0)],
                  "status": st, "verdict": vt})

    # 5. Fall from the top (the timing table's closes, so the numbers match it)
    v = [(c["low_close"] / c["top_close"] - 1) * 100 for c in lows]
    cl = (cur["low_close"] / cur["top_close"] - 1) * 100
    nw = (latest_c / cur["top_close"] - 1) * 100
    shrinking = all(x < y for x, y in zip(v, v[1:]))
    if cl > v[-1]:
        st, vt = "holds", (f"Yes: smaller than {lows[-1]['low'].year}'s"
                           + (", as each fall has been" if shrinking else ""))
    else:
        st, vt = "broken", f"No: deeper than {lows[-1]['low'].year}'s ({_pct(v[-1])})"
    cheap.append({"label": "Fall from the top (each cycle's smaller than the last)",
                  "cells": [_pct(x) for x in v] + [_pct(cl), _pct(nw)], "status": st, "verdict": vt})

    # 6. Price vs the 200-week MA at the low
    v = [_at(S["vs200w"], c["low"]) for c in lows]
    cl, nw = _at(S["vs200w"], cur["low"]), _at(S["vs200w"], last)
    if cl <= max(v):
        st = "holds"
        vt = "Yes: at or below it, like every past low" + ("; deeper than any past low" if cl < min(v) else "")
    else:
        st, vt = "not_yet", "Not yet: every past low was at or below it"
    cheap.append({"label": "Price vs the 200-week MA at the low",
                  "cells": [_pct(x) for x in v] + [_pct(cl), _pct(nw)], "status": st, "verdict": vt})

    # 7. Pi Cycle Bottom
    cells = []
    for c in lows:
        w = S["pi_bot"].loc[str(c["top"]):str(c["next"])].dropna()
        hit = w[w < 1]
        cells.append(f"fired {_rel((hit.index[0].date() - c['low']).days, 'low')}" if len(hit) else "never fired")
    w = S["pi_bot"].loc[str(cur["top"]):str(last)].dropna()
    hit = w[w < 1]
    nw = _at(S["pi_bot"], last)
    if len(hit):
        fd = hit.index[0].date()
        cells.append(f"fired {_fd(fd)}")
        st, vt = "holds", f"Yes: fired {_fd(fd)}"
    else:
        mn, md = _ext(S["pi_bot"], cur["top"], last, "min")
        cells.append(f"not fired (closest {_num(mn)}, {_fm(md)})")
        st, vt = "not_yet", f"Not yet: fires below 1.00 (now {_num(nw)})"
    slow.append({"label": "Pi Cycle Bottom (150-day MA under 0.745× the 471-day MA)",
                 "cells": cells + [_num(nw)], "status": st, "verdict": vt})

    # 8. Puell multiple, lowest of the bear
    v = [_ext(S["puell"], c["top"], bear_end(c), "min")[0] for c in lows]
    cl, cd = _ext(S["puell"], cur["top"], last, "min")
    nw = _at(S["puell"], last)
    st, vt = _range_verdict(cl, v, _num)
    slow.append({"label": "Puell multiple, lowest of the bear (new-coin issuance ÷ its 1-year average)",
                 "cells": [_num(x) for x in v] + [f"{_num(cl)} ({_fm(cd)})", _num(nw)],
                 "status": st, "verdict": vt})

    # 9. Realized-cap drawdown at the low
    v = [_at(S["rcap_dd"], c["low"]) for c in lows]
    cl, nw = _at(S["rcap_dd"], cur["low"]), _at(S["rcap_dd"], last)
    st, vt = _range_verdict(cl, v, lambda x: _pct(x))
    slow.append({"label": "Realized-cap drawdown at the low (it usually keeps falling after)",
                 "cells": [_pct(x, 1) for x in v] + [_pct(cl, 1), _pct(nw, 1)],
                 "status": st, "verdict": vt})

    # 10. Miner stress: deepest drop of the 7-day-average hash rate in the 4 months before the low
    hdd = _hash_drawdown()
    hash_ok = hdd is not None
    if hash_ok:
        def pre(lowd):
            return _ext(hdd, lowd - timedelta(days=HASH_LOOKBACK_D), lowd, "min")[0]
        v = [pre(c["low"]) for c in lows]
        cl, nw = pre(cur["low"]), _at(hdd, last)
        if None in v or cl is None:
            hash_ok = False
        else:
            st, vt = _range_verdict(cl, v, lambda x: _pct(x))
            slow.append({"label": "Miner stress: deepest drop in hash rate (7-day avg) from its 1-year "
                                  "peak, in the 4 months before the low",
                         "cells": [_pct(x) for x in v] + [_pct(cl), _pct(nw) if nw is not None else "—"],
                         "status": st, "verdict": vt})

    n_cheap = sum(r["status"] == "holds" for r in cheap)
    n_slow = sum(r["status"] == "holds" for r in slow)
    notes = [
        "**Classic top signals that fired:** "
        + ", ".join(f"{n}/{len(TOP_ROWS)} in {t['top'].year}" for n, t in zip(fired_counts, tops)) + ".",
        f"**At this cycle's low so far ({_fd(cur['low'])}):** {n_cheap} of {len(cheap)} cheapness "
        f"patterns hold, and {n_slow} of {len(slow)} slower confirmations have fired.",
    ]
    if on_time and fired_counts[-1] == 0:
        notes.insert(1, f"**Only the halving clock caught the {tops[-1]['top'].year} top:** "
                        f"{h2p[-1]} days after the halving, between the last two cycles ({lo2} and {hi2}).")
    return {
        "schema": 1,
        "tops": {"columns": top_cols, "col_dates": [_fd(t["top"]) for t in tops],
                 "rows": top_rows, "fired_counts": fired_counts},
        "bottoms": {"columns": bot_cols, "col_dates": bot_col_dates,
                    "groups": [{"title": "Cheapness: is BTC as cheap as at past lows?", "rows": cheap},
                               {"title": "Slower confirmations", "rows": slow}],
                    "n_cheap": n_cheap, "n_cheap_total": len(cheap),
                    "n_slow": n_slow, "n_slow_total": len(slow)},
        "notes": notes,
        "hash_ok": hash_ok,
        "asof": today.isoformat(), "data_through": last.isoformat(),
        "cur_low": cur["low"].isoformat(), "latest_close": [latest_d, round(float(latest_c), 2)],
    }


if __name__ == "__main__":
    r = cycle_indicator_table()
    print("TOPS", r["tops"]["columns"], r["tops"]["col_dates"])
    for row in r["tops"]["rows"]:
        print(f"  {row['label'][:44]:44s} | " + " | ".join(row["cells"]) + f" || {row['verdict']}")
    print("BOTTOMS", r["bottoms"]["columns"], r["bottoms"]["col_dates"])
    for g in r["bottoms"]["groups"]:
        print(" ", g["title"])
        for row in g["rows"]:
            print(f"    {row['label'][:44]:44s} | " + " | ".join(row["cells"]) + f" || {row['verdict']}")
    for n in r["notes"]:
        print("-", n)
    print("data through", r["data_through"], "| asof", r["asof"], "| hash_ok", r["hash_ok"])
