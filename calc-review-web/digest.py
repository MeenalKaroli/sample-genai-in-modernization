"""Turn ANY uploaded inventory into something the model can reason about.

Three kinds:
  - server_inventory : RVTools / server list (has vCPU/RAM columns)  -> existing sizing pipeline
  - billing          : a cloud bill / cost export (GCP, AWS CUR, Azure, or similar: has a cost column and a
                       service/SKU/description column)                  -> aggregated by service + SKU
  - table            : anything else (application list, DB list, storage list...) -> first rows as text
"""
import math
import re
from collections import defaultdict

import sizing

HOURS_PER_MONTH = 730


def _norm(h):
    return re.sub(r"[^a-z0-9]", "", str(h or "").lower())


BILL_COLS = {
    "cost": ["unroundedcost", "cost", "costinbillingcurrency", "pretaxcost", "lineitemunblendedcost",
             "unblendedcost", "amortizedcost", "costusd", "amount", "charge", "extendedcost"],
    "service": ["servicedescription", "service", "servicename", "productname", "product", "metercategory",
                "lineitemproductcode", "productservicecode", "servicefamily", "consumedservice"],
    "sku": ["skudescription", "sku", "metername", "metersubcategory", "lineitemusagetype", "usagetype",
            "lineitemlineitemdescription", "itemdescription", "description", "resourcetype"],
    "usage": ["usageamount", "usagequantity", "quantity", "lineitemusageamount", "consumedquantity", "usage"],
    "unit": ["usageunit", "unitofmeasure", "unit", "pricingunit", "unitofmeasurement"],
    "region": ["region", "location", "resourcelocation", "productregion", "regionname", "zone"],
    "credit": ["credittype", "chargetype", "lineitemlineitemtype", "costtype"],
    "pricing_model": ["consumptionmodeldescription", "pricingmodel", "purchaseoption", "pricingterm",
                      "reservationtype", "savingsplan", "commitment"],
    "project": ["projectname", "project", "subscriptionname", "accountname", "linkedaccount",
                "resourcegroup", "lineitemusageaccountid", "billingaccountname"],
    "start": ["usagestartdate", "usagestart", "startdate", "date", "lineitemusagestartdate"],
    "end": ["usageenddate", "usageend", "enddate", "lineitemusageenddate"],
}
CREDIT_WORDS = re.compile(r"credit|discount|offset|benefit|refund|promotion|savingsplannegation|tax", re.I)
SERVER_HINT_COLS = set(sizing.GENERIC_COLS["vcpu"] + sizing.GENERIC_COLS["cores_per_cpu"])


def _find_header(rows, scan=15):
    best = (None, -1)
    for i, row in enumerate(rows[:scan]):
        filled = sum(1 for c in row if str(c or "").strip())
        if filled > best[1]:
            best = (i, filled)
    return best[0]


def _col(hdr, key):
    cands = BILL_COLS[key]
    for c in cands:                      # exact
        for i, h in enumerate(hdr):
            if h == c:
                return i
    for c in cands:                      # contains
        if len(c) < 4:
            continue
        for i, h in enumerate(hdr):
            if c in h:
                return i
    return None


def _currency(raw_header):
    for h in raw_header:
        m = re.search(r"\((.)\)|\b(INR|USD|EUR|GBP|AED|SGD)\b", str(h or ""))
        if m:
            return m.group(1) or m.group(2)
    return ""


def _pick_table(tables):
    """Choose the sheet with most rows that has a cost-like column; else the biggest sheet."""
    best, best_bill = None, None
    for name, rows in tables.items():
        if not rows:
            continue
        hi = _find_header(rows)
        hdr = [_norm(c) for c in rows[hi]]
        if best is None or len(rows) > len(best[1]):
            best = (name, rows, hi, hdr)
        if _col(hdr, "cost") is not None and _col(hdr, "service") is not None:
            if best_bill is None or len(rows) > len(best_bill[1]):
                best_bill = (name, rows, hi, hdr)
    return best_bill or best, best_bill is not None


def _fmt(n):
    if n is None:
        return "-"
    a = abs(n)
    if a >= 100:
        return f"{n:,.0f}"
    if a >= 1:
        return f"{n:,.2f}"
    return f"{n:.4g}"


def _hourly_unit(unit):
    u = (unit or "").lower()
    return "hour" in u and "month" not in u


def digest_billing(rows, hi, hdr, raw_hdr, filename):
    idx = {k: _col(hdr, k) for k in BILL_COLS}
    get = lambda r, k: (r[idx[k]] if idx[k] is not None and idx[k] < len(r) else None)
    groups = defaultdict(lambda: {"usage": 0.0, "cost": 0.0, "lines": 0, "projects": set(), "regions": set()})
    credits = defaultdict(float)
    by_service = defaultdict(float)
    by_project = defaultdict(float)
    starts, ends = [], []
    gross = 0.0
    for r in rows[hi + 1:]:
        if not any(str(c or "").strip() for c in r):
            continue
        service = str(get(r, "service") or "").strip()
        sku = str(get(r, "sku") or "").strip()
        cost = sizing._num(get(r, "cost"), 0.0) or 0.0
        if not service and not sku:
            continue                                   # total / footer rows
        credit = str(get(r, "credit") or "").strip()
        if credit and CREDIT_WORDS.search(credit) or (cost < 0 and not sizing._num(get(r, "usage"))):
            credits[f"{service} - {credit or 'credit'}"] += cost
            continue
        unit = str(get(r, "unit") or "").strip()
        model = str(get(r, "pricing_model") or "").strip()
        model = "" if model.lower() in ("default", "ondemand", "on demand", "usage") else model
        key = (service, sku, unit, model)
        g = groups[key]
        g["usage"] += sizing._num(get(r, "usage"), 0.0) or 0.0
        g["cost"] += cost
        g["lines"] += 1
        if get(r, "project"):
            g["projects"].add(str(get(r, "project"))[:40])
        if get(r, "region"):
            g["regions"].add(str(get(r, "region"))[:30])
        by_service[service] += cost
        by_project[str(get(r, "project") or "-")[:40]] += cost
        gross += cost
        for k, lst in (("start", starts), ("end", ends)):
            v = get(r, k)
            if v:
                lst.append(str(v)[:10])
    cur = _currency(raw_hdr)
    if not cur:
        ci = next((i for i, h in enumerate(hdr) if h in ("billingcurrency", "currency", "currencycode",
                                                        "lineitemcurrencycode")), None)
        if ci is not None and len(rows) > hi + 1 and ci < len(rows[hi + 1]):
            cur = str(rows[hi + 1][ci] or "").strip()[:4]
    items = sorted(groups.items(), key=lambda kv: -kv[1]["cost"])
    covered, top = 0.0, []
    for (service, sku, unit, model), g in items:
        if g["cost"] <= 0 and len(top) >= 40:
            continue
        top.append(((service, sku, unit, model), g))
        covered += max(g["cost"], 0)
        if len(top) >= 160:
            break
    credit_total = sum(credits.values())
    period = f"{min(starts)} to {max(ends)}" if starts and ends else "unknown"

    lines = [f"Source: cloud billing / cost export ({filename}). Period: {period}. Currency: {cur or 'as in file'}.",
             f"Gross usage cost: {_fmt(gross)}; credits/discounts: {_fmt(credit_total)}; net: {_fmt(gross + credit_total)}.",
             f"Distinct service+SKU lines: {len(groups)}; the {len(top)} largest below cover "
             f"{(covered / gross * 100 if gross else 0):.1f}% of gross cost.",
             "", "Cost by service:"]
    for s, c in sorted(by_service.items(), key=lambda kv: -kv[1])[:25]:
        lines.append(f"- {s}: {_fmt(c)} ({(c / gross * 100 if gross else 0):.1f}%)")
    lines += ["", "Cost by project/account (top 12):"]
    for p, c in sorted(by_project.items(), key=lambda kv: -kv[1])[:12]:
        lines.append(f"- {p}: {_fmt(c)}")
    if credits:
        lines += ["", "Credits/discounts (top 8):"]
        for k, v in sorted(credits.items(), key=lambda kv: kv[1])[:8]:
            lines.append(f"- {k}: {_fmt(v)}")
    summary = "\n".join(lines)

    det = [summary, "",
           "Line items, largest first. avg_units = usage / 730 h for hourly units (e.g. 'hour' of cores = average vCPUs "
           "running; 'gibibyte hour' = average GiB of RAM). 'gibibyte month' is already an average monthly size.",
           "service | sku | pricing model | usage | unit | avg_units | cost | projects"]
    for (service, sku, unit, model), g in top:
        avg = g["usage"] / HOURS_PER_MONTH if _hourly_unit(unit) else None
        det.append(f"{service} | {sku} | {model or '-'} | {_fmt(g['usage'])} | {unit or '-'} | "
                   f"{_fmt(avg) if avg is not None else '-'} | {_fmt(g['cost'])} | "
                   f"{', '.join(sorted(g['projects']))[:80]}")
    return {"kind": "billing", "summary": summary, "detail": "\n".join(det), "currency": cur, "gross": gross}


def digest_table(rows, hi, filename, sheet):
    hdr = [str(c or "") for c in rows[hi]]
    body = [r for r in rows[hi + 1:] if any(str(c or "").strip() for c in r)]
    out = [" | ".join(hdr)]
    for r in body[:200]:
        out.append(" | ".join(str(c if c is not None else "")[:40] for c in r[:len(hdr)]))
    summary = (f"Source: table '{sheet}' in {filename}: {len(body)} rows, columns: {', '.join(h for h in hdr if h)[:600]}.")
    detail = summary + "\n\nRows (first 200):\n" + "\n".join(out)
    return {"kind": "table", "summary": summary + "\n\nFirst rows:\n" + "\n".join(out[:15]), "detail": detail}


def build_digest(data, filename):
    tables = sizing._read_tables(data, filename)
    # 1) classic server inventory (RVTools / server list) -> existing sizing pipeline
    if "vInfo" in tables or "tabvInfo" in tables:
        return {"kind": "server_inventory"}
    choice, is_bill = _pick_table(tables)
    if choice is None:
        raise ValueError("The file is empty.")
    sheet, rows, hi, hdr = choice
    if not is_bill and any(h in SERVER_HINT_COLS for h in hdr):
        try:
            kind, servers = sizing.parse_inventory(data, filename)
            if servers:
                return {"kind": "server_inventory"}
        except Exception:
            pass
    if is_bill:
        return digest_billing(rows, hi, hdr, rows[hi], filename)
    return digest_table(rows, hi, filename, sheet)
