"""Turn ANY uploaded inventory into something the model can reason about.

Three kinds:
  - server_inventory : RVTools / server list (has vCPU/RAM columns)  -> existing sizing pipeline
  - billing          : a cloud bill / cost export (GCP, AWS CUR, Azure, or similar: has a cost column and a
                       service/SKU/description column)                  -> aggregated by service + SKU
  - table            : anything else (application list, DB list, storage list...) -> first rows as text
"""
import datetime as _dt
import math
import re
from collections import defaultdict

import sizing

HOURS_PER_MONTH = 730
TABLE_HEADER = "service | sku | region | pricing model | monthly usage | unit | monthly avg capacity | monthly cost | projects"


def _norm(h):
    return re.sub(r"[^a-z0-9]", "", str(h or "").lower())


BILL_COLS = {
    "cost": ["unroundedsubtotal", "subtotal", "netcost", "unroundedcost", "cost", "costinbillingcurrency", "pretaxcost", "lineitemunblendedcost",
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
    "savings": ["negotiatedsavings", "savingsprograms", "othersavings", "discount"],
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


_HOUR_RX = re.compile(r"hour|\bhrs?\b|\bhr\b|-hrs?\b|\bh\b")
_MONTH_RX = re.compile(r"month|\bmo\b|-mo\b|\bmos\b|/mo\b")
_SECOND_RX = re.compile(r"second|\bsec\b|\bs\b")


def _hourly_unit(unit):
    u = (unit or "").lower()
    return bool(_HOUR_RX.search(u)) and not _MONTH_RX.search(u)


REGION_HINTS = [   # (pattern, group to return: 1 = the captured name, 0 = the whole match)
    (r"\bin (Mumbai|Delhi|Americas|EMEA|APAC|Asia|Europe|Singapore|Tokyo|Sydney|London|Frankfurt|Iowa|Virginia|Oregon)\b", 1),
    (r"\b(?:us|asia|europe|me|africa|australia|northamerica|southamerica)-[a-z]+\d\b", 0),
    (r"\b(US|EU|Asia) Multi-?region\b", 1),
    (r"\b(US|EU) Regional\b", 1),
]
GCP_REGION_TO_AWS = {"mumbai": "ap-south-1", "asia-south1": "ap-south-1", "delhi": "ap-south-2", "asia-south2": "ap-south-2",
                     "americas": "us-east-1", "us": "us-east-1", "us-central1": "us-east-1", "iowa": "us-east-1",
                     "virginia": "us-east-1", "us-east4": "us-east-1", "oregon": "us-west-2", "us-west1": "us-west-2",
                     "singapore": "ap-southeast-1", "asia-southeast1": "ap-southeast-1", "tokyo": "ap-northeast-1",
                     "sydney": "ap-southeast-2", "london": "eu-west-2", "frankfurt": "eu-central-1", "eu": "eu-west-1",
                     "emea": "eu-west-1", "europe": "eu-west-1", "apac": "ap-southeast-1", "asia": "ap-southeast-1"}


def region_hint(sku, region_col=""):
    if region_col:
        return str(region_col)[:30]
    for rx, grp in REGION_HINTS:
        m = re.search(rx, sku or "", re.I)
        if m:
            v = m.group(grp)
            return v if grp == 0 else v[:1].upper() + v[1:] if len(v) > 2 else v.upper()
    return ""


# Azure, Oracle Cloud, more GCP and plain city names -> AWS region (normalised: lower case, no spaces/dashes)
OTHER_REGION_TO_AWS = {
    # Azure
    "centralindia": "ap-south-1", "westindia": "ap-south-1", "southindia": "ap-south-2", "jioindiawest": "ap-south-1",
    "eastus": "us-east-1", "eastus2": "us-east-2", "centralus": "us-east-2", "northcentralus": "us-east-2",
    "southcentralus": "us-east-2", "westus": "us-west-1", "westus2": "us-west-2", "westus3": "us-west-2",
    "canadacentral": "ca-central-1", "brazilsouth": "sa-east-1", "westeurope": "eu-west-1", "northeurope": "eu-west-1",
    "uksouth": "eu-west-2", "ukwest": "eu-west-2", "francecentral": "eu-west-3", "germanywestcentral": "eu-central-1",
    "swedencentral": "eu-north-1", "switzerlandnorth": "eu-central-2", "italynorth": "eu-south-1",
    "southeastasia": "ap-southeast-1", "eastasia": "ap-east-1", "japaneast": "ap-northeast-1", "japanwest": "ap-northeast-3",
    "koreacentral": "ap-northeast-2", "australiaeast": "ap-southeast-2", "australiasoutheast": "ap-southeast-4",
    "uaenorth": "me-central-1", "qatarcentral": "me-central-1", "southafricanorth": "af-south-1",
    "indonesiacentral": "ap-southeast-3", "malaysiawest": "ap-southeast-5",
    # Oracle Cloud
    "apmumbai1": "ap-south-1", "aphyderabad1": "ap-south-2", "usashburn1": "us-east-1", "usphoenix1": "us-west-2",
    "apsingapore1": "ap-southeast-1", "aptokyo1": "ap-northeast-1", "apsydney1": "ap-southeast-2",
    "eufrankfurt1": "eu-central-1", "uklondon1": "eu-west-2", "medubai1": "me-central-1",
    # more GCP
    "asiaeast1": "ap-east-1", "asianortheast1": "ap-northeast-1", "asiasoutheast2": "ap-southeast-3",
    "australiasoutheast1": "ap-southeast-2", "europewest1": "eu-west-1", "europewest2": "eu-west-2",
    "europewest3": "eu-central-1", "europewest4": "eu-west-1", "uswest2": "us-west-2", "useast1": "us-east-1",
    "useast5": "us-east-2", "mecentral1": "me-central-1",
    # plain names
    "hyderabad": "ap-south-2", "chennai": "ap-south-2", "pune": "ap-south-1", "bangalore": "ap-south-1",
    "bengaluru": "ap-south-1", "india": "ap-south-1", "dubai": "me-central-1", "uae": "me-central-1",
    "jakarta": "ap-southeast-3", "seoul": "ap-northeast-2", "hongkong": "ap-east-1", "ireland": "eu-west-1",
    "paris": "eu-west-3", "stockholm": "eu-north-1", "ohio": "us-east-2", "california": "us-west-1",
    "canada": "ca-central-1", "saopaulo": "sa-east-1", "capetown": "af-south-1", "bahrain": "me-south-1",
}
AWS_REGION_RX = re.compile(r"^(us|eu|ap|sa|ca|me|af|il|mx)-(north|south|east|west|central|northeast|southeast|northwest|southwest)-\d$")


def aws_region_for(hint):
    h = (hint or "").lower().replace(" multi-region", "").replace(" multiregion", "").replace(" regional", "").strip()
    if AWS_REGION_RX.match(h):                     # already an AWS region (AWS bills)
        return h
    if h in GCP_REGION_TO_AWS:
        return GCP_REGION_TO_AWS[h]
    key = re.sub(r"[^a-z0-9]", "", h)
    if key in OTHER_REGION_TO_AWS:
        return OTHER_REGION_TO_AWS[key]
    for name, reg in OTHER_REGION_TO_AWS.items():  # e.g. "Central India (Pune)" or "azure-centralindia"
        if len(name) > 4 and name in key:
            return reg
    return ""


def detect_period(starts, ends, filename, today=None):
    """Returns (months, label). Uses usage dates if present, else a date range in the file name (e.g. GCP exports
    named 2026-09-01___2026-12-31). The end is capped at today because a report cannot contain future usage."""
    today = today or _dt.date.today()

    def parse(x):
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d"):
            try:
                return _dt.datetime.strptime(str(x)[:10], fmt).date()
            except ValueError:
                pass
        return None
    d1 = d2 = None
    src = ""
    m = re.findall(r"(20\d\d)[-_.]?(\d\d)[-_.]?(\d\d)", filename or "")      # an explicit range in the file name wins
    if len(m) >= 2:
        try:
            d1, d2, src = _dt.date(*map(int, m[0])), _dt.date(*map(int, m[-1])), "dates in the file name"
        except ValueError:
            d1 = d2 = None
    if starts and not ends:            # exports with one date column (Azure "Date", daily rows)
        ends = starts
    if not d1 and starts and ends:
        ps = sorted(d for d in map(parse, starts) if d)
        pe = sorted(d for d in map(parse, ends) if d)
        if ps and pe:      # ignore stray back-dated / late rows: 2nd and 98th percentile
            d1 = ps[int(len(ps) * 0.02)]
            d2 = pe[min(len(pe) - 1, int(len(pe) * 0.98))]
            src = "usage dates in the file"
    if not d1 or not d2 or d2 < d1:
        return 1.0, "unknown (assumed 1 month - ask the user to confirm)"
    capped = min(d2, today)
    days = max(1, (capped - d1).days + 1)
    months = round(days / 30.4167, 2)
    label = f"{d1} to {d2}" + (f" (usage up to {capped}, today)" if capped < d2 else "") + f" = {days} days ≈ {months} months, from {src}"
    return max(months, 0.03), label


def _monthly_units(usage, unit, months):
    """Average monthly figure for capacity-type units (vCPU, GiB RAM, GiB stored)."""
    u = (unit or "").lower()
    if _MONTH_RX.search(u):                                   # GB-Mo, GB Months, 1 GB/Month
        return usage / months
    if _SECOND_RX.search(u) and not _HOUR_RX.search(u):
        return usage / 3600 / HOURS_PER_MONTH / months
    if _HOUR_RX.search(u):                                    # Hrs, 1 Hour, OCPU Hours, ByteHrs handled as month above
        return usage / HOURS_PER_MONTH / months
    return None


def digest_billing(rows, hi, hdr, raw_hdr, filename, months_override=None):
    idx = {k: _col(hdr, k) for k in BILL_COLS}
    sav_cols = [i for i, h in enumerate(hdr) if any(c in h for c in BILL_COLS["savings"])]
    get = lambda r, k: (r[idx[k]] if idx[k] is not None and idx[k] < len(r) else None)
    groups = defaultdict(lambda: {"usage": 0.0, "cost": 0.0, "lines": 0, "projects": set(), "regions": set()})
    credits = defaultdict(float)
    by_service = defaultdict(float)
    by_project = defaultdict(float)
    by_region = defaultdict(float)
    starts, ends = [], []
    gross, savings = 0.0, 0.0
    for r in rows[hi + 1:]:
        if not any(str(c or "").strip() for c in r):
            continue
        service = str(get(r, "service") or "").strip()
        sku = str(get(r, "sku") or "").strip()
        cost = sizing._num(get(r, "cost"), 0.0) or 0.0
        if not service and not sku:
            continue                                   # total / footer rows
        savings += sum(sizing._num(r[i], 0.0) or 0.0 for i in sav_cols if i < len(r) and i != idx["cost"])
        credit = str(get(r, "credit") or "").strip()
        if credit and CREDIT_WORDS.search(credit) or (cost < 0 and (not sizing._num(get(r, "usage")) or "free tier" in sku.lower())):
            credits[f"{service} - {credit or sku or 'credit'}"] += cost
            continue
        unit = str(get(r, "unit") or "").strip()
        model = str(get(r, "pricing_model") or "").strip()
        model = "" if model.lower() in ("default", "ondemand", "on demand", "usage") else model
        reg = region_hint(sku, get(r, "region"))
        key = (service, sku, unit, model)
        g = groups[key]
        g["usage"] += sizing._num(get(r, "usage"), 0.0) or 0.0
        g["cost"] += cost
        g["lines"] += 1
        if get(r, "project"):
            g["projects"].add(str(get(r, "project"))[:40])
        if reg:
            g["regions"].add(reg)
        by_service[service] += cost
        by_project[str(get(r, "project") or "-")[:40]] += cost
        by_region[reg or "global / unspecified"] += cost
        gross += cost
        for k, lst in (("start", starts), ("end", ends)):
            v = get(r, k)
            if v:
                lst.append(str(v)[:10])
    months, period = detect_period(starts, ends, filename)
    if months_override:
        months, period = float(months_override), f"{months_override} months (confirmed by user)"
    cur = _currency(raw_hdr)
    if not cur:
        ci = next((i for i, h in enumerate(hdr) if h in ("billingcurrency", "currency", "currencycode",
                                                        "lineitemcurrencycode")), None)
        if ci is not None and len(rows) > hi + 1 and ci < len(rows[hi + 1]):
            cur = str(rows[hi + 1][ci] or "").strip()[:4]
    items = sorted(groups.items(), key=lambda kv: -kv[1]["cost"])
    covered, top = 0.0, []
    for (service, sku, unit, model), g in items:
        if g["cost"] <= 0:
            continue                                   # zero-cost lines (licence meters, free egress) would double count
        top.append(((service, sku, unit, model), g))
        covered += g["cost"]
        if len(top) >= 160:
            break
    credit_total = sum(credits.values())
    pm = lambda x: x / months
    cost_label = hdr[idx["cost"]] if idx["cost"] is not None else "cost"

    lines = [f"Source: cloud billing / cost export ({filename}). Currency: {cur or 'as in file'}.",
             f"BILLING PERIOD: {period}. ALL figures below are MONTHLY AVERAGES (file totals ÷ {months}).",
             f"Monthly cost (column '{cost_label}'): {_fmt(pm(gross))}"
             + (f"; discounts already applied in the file: {_fmt(pm(savings))}" if savings else "")
             + (f"; credits: {_fmt(pm(credit_total))}" if credits else "")
             + f". File total for the period: {_fmt(gross)}.",
             f"Distinct service+SKU lines: {len(groups)}; the {len(top)} largest below cover "
             f"{(covered / gross * 100 if gross else 0):.1f}% of cost.",
             "", "Monthly cost by service:"]
    for s_, c in sorted(by_service.items(), key=lambda kv: -kv[1])[:25]:
        lines.append(f"- {s_}: {_fmt(pm(c))} ({(c / gross * 100 if gross else 0):.1f}%)")
    lines += ["", "Monthly cost by source region (from SKU names) → suggested AWS region:"]
    for rg, c in sorted(by_region.items(), key=lambda kv: -kv[1])[:10]:
        lines.append(f"- {rg}: {_fmt(pm(c))} ({(c / gross * 100 if gross else 0):.1f}%)"
                     + (f" → {aws_region_for(rg)}" if aws_region_for(rg) else ""))
    if len(by_project) > 1:
        lines += ["", "Monthly cost by project/account (top 12):"]
        for p_, c in sorted(by_project.items(), key=lambda kv: -kv[1])[:12]:
            lines.append(f"- {p_}: {_fmt(pm(c))}")
    if credits:
        lines += ["", "Credits/discounts (monthly, top 8):"]
        for k, v in sorted(credits.items(), key=lambda kv: kv[1])[:8]:
            lines.append(f"- {k}: {_fmt(pm(v))}")
    summary = "\n".join(lines)

    det = [summary, "",
           "Line items, largest first, all MONTHLY (period totals ÷ months). 'monthly avg capacity' = average running "
           "capacity: for 'hour' of cores = average vCPUs; 'gibibyte hour' = average GiB RAM; 'second' of CPU = average "
           "vCPUs; 'gibibyte second' = average GiB; 'gibibyte month' = average GiB stored. Size AWS resources from these "
           "monthly figures, never from the period totals.",
           TABLE_HEADER]
    for (service, sku, unit, model), g in top:
        cap = _monthly_units(g["usage"], unit, months)
        det.append(f"{service} | {sku} | {', '.join(sorted(g['regions']))[:30] or '-'} | {model or '-'} | "
                   f"{_fmt(pm(g['usage']))} | {unit or '-'} | {_fmt(cap) if cap is not None else '-'} | "
                   f"{_fmt(pm(g['cost']))} | {', '.join(sorted(g['projects']))[:60]}")
    return {"kind": "billing", "summary": summary, "detail": "\n".join(det), "currency": cur, "gross": pm(gross),
            "months": months, "period": period}


def digest_table(rows, hi, filename, sheet):
    hdr = [str(c or "") for c in rows[hi]]
    body = [r for r in rows[hi + 1:] if any(str(c or "").strip() for c in r)]
    out = [" | ".join(hdr)]
    for r in body[:200]:
        out.append(" | ".join(str(c if c is not None else "")[:40] for c in r[:len(hdr)]))
    summary = (f"Source: table '{sheet}' in {filename}: {len(body)} rows, columns: {', '.join(h for h in hdr if h)[:600]}.")
    detail = summary + "\n\nRows (first 200):\n" + "\n".join(out)
    return {"kind": "table", "summary": summary + "\n\nFirst rows:\n" + "\n".join(out[:15]), "detail": detail}


def build_digest(data, filename, months_override=None):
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
        return digest_billing(rows, hi, hdr, rows[hi], filename, months_override)
    return digest_table(rows, hi, filename, sheet)
