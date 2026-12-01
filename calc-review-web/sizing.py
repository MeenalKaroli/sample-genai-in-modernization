"""Inventory parsing and EC2 sizing for the Calculator Review tool.

Supports:
  - RVTools exports (.xlsx with a vInfo sheet; vCPU sheet used for CPU utilization)
  - Simple server lists (.xlsx/.xls/.csv) with flexible column names, including the
    AWS Migration Portfolio Assessment "Servers" sheet.
Produces grouped EC2 + EBS entries for the AWS Pricing Calculator MCP (build_estimate).
"""
import csv
import io
import math
import re

# --------------------------------------------------------------------------- instance catalogue
SIZES = [("large", 2), ("xlarge", 4), ("2xlarge", 8), ("4xlarge", 16), ("8xlarge", 32),
         ("12xlarge", 48), ("16xlarge", 64), ("24xlarge", 96), ("48xlarge", 192)]
FAMILY_RATIO = [("c", 2), ("m", 4), ("r", 8)]          # GiB per vCPU, cheapest first
BURSTABLE = [("t3.micro", 2, 1), ("t3.small", 2, 2), ("t3.medium", 2, 4), ("t3.large", 2, 8)]
NONPROD_PATTERN = re.compile(r"(^|[^a-z])(dev|test|tst|uat|qa|stg|stage|staging|sandbox|sbx|lab|demo|poc|nonprod|non-prod)([^a-z]|$)", re.I)


# Approximate us-east-1 Linux On-Demand $/hour for a .large (2 vCPU); scales linearly with size.
LARGE_PRICE = {"c7i": 0.08925, "m7i": 0.1008, "r7i": 0.1323, "c6i": 0.085, "m6i": 0.096, "r6i": 0.126}
BURSTABLE_PRICE = {"t3.micro": 0.0104, "t3.small": 0.0208, "t3.medium": 0.0416, "t3.large": 0.0832}


def instance_catalog(generation="7i", allow_burstable=False):
    """Instance types the AI may choose from: name, vCPU, GiB, relative $/h."""
    cat = []
    if allow_burstable:
        cat += [{"type": n, "vcpu": c, "mem_gib": m, "usd_hr": BURSTABLE_PRICE[n]} for n, c, m in BURSTABLE]
    for fam, ratio in FAMILY_RATIO:
        f = f"{fam}{generation}"
        for size, c in SIZES:
            cat.append({"type": f"{f}.{size}", "vcpu": c, "mem_gib": c * ratio,
                        "usd_hr": round(LARGE_PRICE.get(f, 0.1) * c / 2, 4)})
    return cat


def pick_instance(vcpu, mem_gib, generation="7i", allow_burstable=False):
    vcpu = max(1, vcpu)
    mem_gib = max(0.5, mem_gib)
    if allow_burstable:
        for name, c, m in BURSTABLE:
            if vcpu <= c and mem_gib <= m:
                return name
    for size, c in SIZES:
        if c < vcpu:
            continue
        for fam, ratio in FAMILY_RATIO:
            if c * ratio >= mem_gib:
                return f"{fam}{generation}.{size}"
    return f"r{generation}.48xlarge"


# --------------------------------------------------------------------------- helpers
def _num(v, default=None):
    if v is None or v == "":
        return default
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s.startswith("="):                      # unevaluated formula like "=4+4"
        expr = s[1:]
        if re.fullmatch(r"[0-9+\-*/. ()]+", expr):
            try:
                return float(eval(expr, {"__builtins__": {}}, {}))  # arithmetic only
            except Exception:
                return default
        return default
    m = re.search(r"-?\d+(?:[.,]\d+)?", s.replace(",", ""))
    return float(m.group(0)) if m else default


def _pct(v):
    """Utilization as 0..1 from values like 45, '45%', 0.45."""
    n = _num(v)
    if n is None:
        return None
    if isinstance(v, str) and "%" in v:
        n = n / 100.0
    elif n > 1.0:
        n = n / 100.0
    return max(0.0, min(1.0, n))


SQL_PATTERN = re.compile(r"(?<![a-z])(ms)?sql", re.I)   # SQL Server hints; skips MySQL/PostgreSQL/NoSQL


def os_family(text):
    t = (text or "").lower()
    if "red hat" in t or "redhat" in t or "rhel" in t:
        return "rhel"
    if "suse" in t or "sles" in t:
        return "suse"
    return classify_os(t)


def sql_edition(text):
    t = (text or "").lower()
    for ed in ("enterprise", "standard", "web", "express", "developer"):
        if ed in t:
            return ed
    return None


LICENCE_LABEL = {"linux": "Linux", "windows": "Windows", "rhel": "RHEL", "suse": "SUSE",
                 "windows-sql-standard": "Windows + SQL Standard", "windows-sql-enterprise": "Windows + SQL Enterprise",
                 "windows-sql-web": "Windows + SQL Web"}


def licence_for(server, a, ai_is_sql=None):
    """Licence key used for pricing, following the user's licence answers."""
    fam = os_family(server.get("os_text")) if server.get("os_text") else server["os"]
    if fam == "rhel":
        return "rhel" if a["rhel_licence"] == "included" else "linux"
    if fam == "suse":
        return "suse" if a["suse_licence"] == "included" else "linux"
    if fam != "windows":
        return "linux"
    text = f"{server.get('name', '')} {server.get('os_text', '')} {server.get('notes', '')}"
    is_sql = bool(SQL_PATTERN.search(text)) or bool(ai_is_sql)
    choice = a["sql_licence"]
    if not is_sql or choice == "byol":
        return "windows"
    if choice == "detected":
        ed = sql_edition(server.get("notes", "") + " " + server.get("os_text", ""))
        if ed in ("express", "developer"):
            return "windows"
        choice = ed or "standard"
    return {"standard": "windows-sql-standard", "enterprise": "windows-sql-enterprise",
            "web": "windows-sql-web"}.get(choice, "windows")


def classify_os(text):
    t = (text or "").lower()
    if "windows" in t or "win2" in t or "microsoft" in t:
        return "windows"
    return "linux"


def _norm(h):
    return re.sub(r"[^a-z0-9]", "", str(h or "").lower())


# --------------------------------------------------------------------------- readers
def _read_tables(data, filename):
    """Return {sheet_name: [rows as lists]} for xlsx/xls/csv bytes."""
    name = filename.lower()
    if name.endswith(".csv"):
        text = data.decode("utf-8-sig", errors="replace")
        return {"csv": [row for row in csv.reader(io.StringIO(text))]}
    if name.endswith((".xlsx", ".xlsm")):
        import openpyxl
        wb = openpyxl.load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        out = {}
        for ws in wb.worksheets:
            out[ws.title] = [list(r) for r in ws.iter_rows(values_only=True)]
        return out
    raise ValueError("Unsupported file type. Upload an RVTools .xlsx export or a server list as .xlsx or .csv.")


def _header_index(rows, required_any, scan=10):
    """Find the header row (first row containing any of the expected names)."""
    for i, row in enumerate(rows[:scan]):
        normed = [_norm(c) for c in row]
        if any(k in normed for k in required_any):
            return i, normed
    return None, None


def parse_rvtools(tables):
    vinfo = tables.get("vInfo") or tables.get("tabvInfo")
    hi, hdr = _header_index(vinfo, ["vm"])
    if hi is None:
        raise ValueError("RVTools vInfo sheet has no 'VM' header.")
    col = {h: i for i, h in enumerate(hdr)}

    def g(row, *names):
        for n in names:
            i = col.get(_norm(n))
            if i is not None and i < len(row):
                return row[i]
        return None

    cpu_util = {}
    vcpu_sheet = tables.get("vCPU")
    if vcpu_sheet:
        chi, chdr = _header_index(vcpu_sheet, ["vm"])
        if chi is not None:
            cc = {h: i for i, h in enumerate(chdr)}
            for r in vcpu_sheet[chi + 1:]:
                try:
                    vm, mx, ov = r[cc["vm"]], _num(r[cc["max"]]), _num(r[cc["overall"]])
                    if vm and mx and mx > 0 and ov is not None:
                        cpu_util[vm] = max(0.0, min(1.0, ov / mx))
                except (KeyError, IndexError):
                    break

    servers = []
    for r in vinfo[hi + 1:]:
        name = g(r, "VM")
        if not name:
            continue
        mem_mb = _num(g(r, "Memory"), 0) or 0
        active_mb = _num(g(r, "Active Memory"))
        prov = _num(g(r, "Provisioned MiB", "Total disk capacity MiB"), 0) or 0
        in_use = _num(g(r, "In Use MiB"), prov) or prov
        os_text = g(r, "OS according to the VMware Tools") or g(r, "OS according to the configuration file") or ""
        folder = " ".join(str(x) for x in (g(r, "Folder"), g(r, "Annotation"), g(r, "Cluster")) if x)
        servers.append({
            "name": str(name),
            "powered_on": str(g(r, "Powerstate") or "").lower() == "poweredon",
            "template": str(g(r, "Template")).lower() == "true",
            "vcpu": int(_num(g(r, "CPUs"), 1) or 1),
            "mem_gib": mem_mb / 1024.0,
            "storage_gib_provisioned": prov / 1024.0,
            "storage_gib_used": in_use / 1024.0,
            "os": classify_os(os_text),
            "os_text": str(os_text),
            "notes": folder[:200],
            "env": "nonprod" if NONPROD_PATTERN.search(f"{name} {folder}") else "prod",
            "cpu_util": cpu_util.get(name),
            "mem_util": (active_mb / mem_mb) if (active_mb is not None and mem_mb) else None,
        })
    return servers


GENERIC_COLS = {
    "name": ["hostname", "servername", "name", "server", "vm", "vmname", "serverid", "host"],
    "vcpu": ["vcpu", "vcpus", "cpus", "cpu", "cores", "cpucores", "numcpus", "numberofcpus", "vcpucount", "logicalcpus"],
    "cores_per_cpu": ["numcorespercpu", "corespercpu", "corespersocket"],
    "mem_gb": ["ramgb", "memorygb", "memgb", "totalramgb", "ram", "memory", "totalram"],
    "mem_mb": ["memorymb", "rammb", "memorymib", "memmb"],
    "storage_gb": ["storagegb", "diskgb", "storagetotaldisksizegb", "totaldisksizegb", "disksizegb", "storage", "disk",
                   "provisionedstoragegb", "totalstoragegb"],
    "used_storage_gb": ["usedstoragegb", "storageusedgb", "inusegb"],
    "storage_util": ["storageutilization", "storageutil", "diskutilization"],
    "os": ["os", "osname", "operatingsystem", "ostype", "platform"],
    "cpu_util": ["cpuutil", "cpuutilization", "maxcpuusagepctdec", "peakcpu", "cpupeak", "maxcpu", "cpuusage", "avgcpuusagepctdec"],
    "mem_util": ["memutil", "memoryutil", "memutilization", "memoryutilization", "ramutilization", "maxramusagepctdec", "peakmemory", "maxmemory", "avgramutlpctdec"],
    "env": ["environment", "environmenttype", "env", "tier"],
    "power": ["powerstate", "status", "state"],
    "notes": ["application", "applications", "app", "appname", "workload", "role", "serverrole", "database",
              "dbengine", "sqledition", "sqlversion", "software", "installedsoftware", "notes", "description", "comments"],
}


def parse_generic(tables):
    best = None
    for sheet, rows in tables.items():
        hi, hdr = _header_index(rows, GENERIC_COLS["vcpu"] + GENERIC_COLS["cores_per_cpu"])
        if hi is None:
            continue
        if best is None or sheet.lower() in ("servers", "server", "inventory", "csv"):
            best = (sheet, rows, hi, hdr)
    if best is None:
        raise ValueError("Could not find a server table. Include columns such as Name, vCPU, RAM (GB), Storage (GB), OS.")
    _, rows, hi, hdr = best

    def find(key):
        for cand in GENERIC_COLS[key]:
            for i, h in enumerate(hdr):
                if h == cand:
                    return i
        for cand in GENERIC_COLS[key]:            # looser: header contains candidate
            for i, h in enumerate(hdr):
                if cand in h and len(cand) > 3:
                    return i
        return None

    idx = {k: find(k) for k in GENERIC_COLS}
    servers = []
    for n, r in enumerate(rows[hi + 1:], start=1):
        get = lambda k: (r[idx[k]] if idx[k] is not None and idx[k] < len(r) else None)
        vcpu = _num(get("vcpu"))
        cpc = _num(get("cores_per_cpu"))
        if vcpu and cpc and idx["cores_per_cpu"] is not None and "numcpus" in hdr[idx["vcpu"]]:
            vcpu = vcpu * cpc
        mem_gib = _num(get("mem_gb"))
        if mem_gib is None and _num(get("mem_mb")) is not None:
            mem_gib = _num(get("mem_mb")) / 1024.0
        if not vcpu and not mem_gib:
            continue
        storage = _num(get("storage_gb"), 0) or 0
        used = _num(get("used_storage_gb"))
        su = _pct(get("storage_util"))
        if used is None:
            used = storage * su if su is not None else storage
        env_text = str(get("env") or "")
        name = str(get("name") or f"server-{n}")
        power = str(get("power") or "on").lower()
        servers.append({
            "name": name,
            "powered_on": not any(w in power for w in ("off", "stopped", "decom")),
            "template": False,
            "vcpu": int(math.ceil(vcpu or 1)),
            "mem_gib": float(mem_gib or (vcpu or 1) * 4),
            "storage_gib_provisioned": float(storage),
            "storage_gib_used": float(used),
            "os": classify_os(str(get("os") or "")),
            "os_text": str(get("os") or ""),
            "notes": " ".join(str(r[i]) for i in [idx["notes"]] if i is not None and i < len(r) and r[i] is not None)[:200],
            "env": ("nonprod" if (env_text and not re.search(r"prod", env_text, re.I)) or
                    (not env_text and NONPROD_PATTERN.search(name)) or
                    re.search(r"non.?prod", env_text, re.I) else "prod"),
            "cpu_util": _pct(get("cpu_util")),
            "mem_util": _pct(get("mem_util")),
        })
    return servers


def parse_inventory(data, filename):
    tables = _read_tables(data, filename)
    if "vInfo" in tables or "tabvInfo" in tables:
        return "RVTools", parse_rvtools(tables)
    return "Server list", parse_generic(tables)


# --------------------------------------------------------------------------- sizing + grouping
DEFAULT_ANSWERS = {
    "region": "ap-south-1",
    "sizing": "match",             # match | rightsize
    "headroom_pct": 30,
    "include_powered_off": False,
    "storage_basis": "used",       # used | provisioned
    "storage_headroom_pct": 20,
    "prod_pricing": "computeSavings1yr",   # ondemand | computeSavings1yr | computeSavings3yr | instanceSavings1yr | instanceSavings3yr
    "nonprod_pricing": "ondemand",
    "nonprod_hours": "office",     # office | always
    "engine": "ai",                # ai | formula
    "sql_licence": "byol",         # byol | detected | standard | enterprise | web
    "rhel_licence": "byol",        # byol (price as Linux) | included
    "suse_licence": "byol",        # byol (price as Linux) | included
    "generation": "7i",
    "burstable_nonprod": True,
    "alb_count": 0,
    "nat_count": 0,
    "backup_s3_gb": 0,
    "data_transfer_out_gb": 0,
    "estimate_name": "Migration estimate",
}

PRICING = {
    "ondemand": "ondemand",
    "computeSavings1yr": {"model": "computeSavings", "term": "1 Year", "upfrontPayment": "None"},
    "computeSavings3yr": {"model": "computeSavings", "term": "3 Year", "upfrontPayment": "None"},
    "instanceSavings1yr": {"model": "instanceSavings", "term": "1 Year", "upfrontPayment": "None"},
    "instanceSavings3yr": {"model": "instanceSavings", "term": "3 Year", "upfrontPayment": "None"},
}
OFFICE_HOURS_UTIL = 36   # ~12 h x 22 days / 730 h


def merge_answers(answers):
    a = dict(DEFAULT_ANSWERS)
    for k, v in (answers or {}).items():
        if k in a and v not in (None, ""):
            a[k] = type(a[k])(v) if not isinstance(a[k], bool) else (str(v).lower() in ("true", "1", "yes", "on"))
    return a


def eligible_servers(servers, a):
    keep = [s for s in servers if not s["template"] and (s["powered_on"] or a["include_powered_off"])]
    return keep, len(servers) - len(keep)


def formula_target(s, a):
    head = 1 + a["headroom_pct"] / 100.0
    vcpu, mem = s["vcpu"], s["mem_gib"]
    if a["sizing"] == "rightsize":
        if s.get("cpu_util") is not None:
            vcpu = max(1, min(s["vcpu"], math.ceil(s["vcpu"] * max(s["cpu_util"] * head, 0.25))))
        if s.get("mem_util") is not None:
            mem = max(0.5, min(s["mem_gib"], s["mem_gib"] * max(s["mem_util"] * head, 0.25)))
    return vcpu, mem


def size_servers(servers, answers, ai_picks=None):
    """ai_picks: {index in eligible list: {instance_type, target_vcpu, target_mem_gib, is_sql, reason}}.
    Servers without a valid AI pick fall back to the formula (and say so)."""
    a = merge_answers(answers)
    elig, skipped = eligible_servers(servers, a)
    cat = {c["type"]: c for c in instance_catalog(a["generation"], a["burstable_nonprod"])}
    rows = []
    for i, s in enumerate(elig):
        storage = s["storage_gib_used"] if a["storage_basis"] == "used" else s["storage_gib_provisioned"]
        storage = max(8, math.ceil(storage * (1 + a["storage_headroom_pct"] / 100.0)))
        pick = (ai_picks or {}).get(i)
        if pick and pick.get("instance_type") in cat and (s["env"] == "nonprod" or not pick["instance_type"].startswith("t3")):
            itype = pick["instance_type"]
            c = cat[itype]
            vcpu, mem = pick.get("target_vcpu") or c["vcpu"], pick.get("target_mem_gib") or c["mem_gib"]
            reason, by = (pick.get("reason") or "").strip()[:160], "AI"
            if a["sizing"] == "match" and (c["vcpu"] < s["vcpu"] or c["mem_gib"] < s["mem_gib"] * 0.95):
                reason = "⚠ smaller than current specs. " + reason
        else:
            vcpu, mem = formula_target(s, a)
            itype = pick_instance(vcpu, mem, a["generation"],
                                  allow_burstable=(a["burstable_nonprod"] and s["env"] == "nonprod"))
            by = "Formula"
            reason = ("Cheapest instance covering the target vCPU/RAM." if a["engine"] == "formula"
                      else "AI pick missing or invalid; formula fallback.")
        lic = licence_for(s, a, (pick or {}).get("is_sql"))
        rows.append({**s, "target_vcpu": vcpu, "target_mem_gib": round(float(mem), 1), "instance_type": itype,
                     "storage_gib": storage, "licence": lic, "sized_by": by, "reason": reason})
    return rows, skipped, a


def group_rows(rows):
    groups = {}
    for r in rows:
        key = (r["env"], r["instance_type"], r["licence"])
        g = groups.setdefault(key, {"env": r["env"], "instance_type": r["instance_type"], "os": r["licence"],
                                    "count": 0, "storage_total": 0, "servers": []})
        g["count"] += 1
        g["storage_total"] += r["storage_gib"]
        g["servers"].append(r["name"])
    out = sorted(groups.values(), key=lambda g: (g["env"] != "prod", g["instance_type"], g["os"]))
    for g in out:
        g["storage_per_instance"] = int(math.ceil(g["storage_total"] / g["count"]))
    return out


def build_services(groups, a, generation_override=None, include_extras=True):
    region = a["region"]
    services = []
    for i, g in enumerate(groups, start=1):
        itype = g["instance_type"]
        if generation_override:
            itype = re.sub(r"^([cmr])\d+[a-z]*\.", rf"\g<1>{generation_override}.", itype)
        env_label = "Prod" if g["env"] == "prod" else "Non-Prod"
        pricing_key = a["prod_pricing"] if g["env"] == "prod" else a["nonprod_pricing"]
        if itype.startswith("t3.") and pricing_key.startswith("instanceSavings"):
            pricing_key = "computeSavings1yr"
        cfg = {
            "region": region,
            "description": f"{env_label} {LICENCE_LABEL.get(g['os'], g['os'])} {itype} x{g['count']}",
            "instanceType": itype,
            "workload": g["count"],
            "selectedOS": g["os"],
            "tenancy": "shared",
            "pricingStrategy": PRICING.get(pricing_key, "ondemand"),
            "storageType": "Storage General Purpose gp3 GB Mo",
            "storageAmount": {"value": str(g["storage_per_instance"]), "unit": "gb|NA"},
        }
        if g["env"] != "prod" and a["nonprod_hours"] == "office":
            cfg["utilization"] = str(OFFICE_HOURS_UTIL)
        if i == 1 and a["data_transfer_out_gb"]:
            cfg["dataTransferForEC2"] = {"value": [
                {"entryType": "INBOUND", "value": "0", "unit": "gb_month", "fromRegion": "External"},
                {"entryType": "OUTBOUND", "value": str(int(a["data_transfer_out_gb"])), "unit": "gb_month", "toRegion": "External"},
                {"entryType": "INTRA_REGION", "value": "0", "unit": "gb_month"},
            ]}
        services.append({"service": "ec2Enhancement", "group": env_label, "instance": f"ec2-{i}", "config": cfg})
    if include_extras:
        if a["alb_count"]:
            services.append({"service": "applicationLoadBalancer", "group": "Shared", "config": {
                "region": region, "description": "Application Load Balancer",
                "numberOfApplicationLoadBalancers": str(int(a["alb_count"])),
                "sizeOfDataProcessedForEC2InstanceAndIPAddressTargets": {"value": "5", "unit": "gb|hour"}}})
        if a["nat_count"]:
            services.append({"service": "networkAddressTranslationNatGatewayVpc", "group": "Shared", "config": {
                "region": region, "description": "NAT Gateway",
                "regionalNatGatewayCount": str(int(a["nat_count"])), "regionalNatGatewayAzCount": "2",
                "regionalNatGatewayDataProcessed": {"value": "100", "unit": "gb|month"},
                "numberOfGateways": "0", "dataProcessedPerNATGateway": {"value": "0", "unit": "gb|month"}}})
        if a["backup_s3_gb"]:
            services.append({"service": "amazonS3Standard", "group": "Shared", "estimateFor": "s3Standard", "config": {
                "region": region, "description": "Backups / object storage",
                "s3StandardStorageSize": {"value": str(int(a["backup_s3_gb"])), "unit": "gb|month"}}})
    return services


def sizing_markdown(groups, rows, skipped, kind, a, detail_limit=400):
    prod = sum(g["count"] for g in groups if g["env"] == "prod")
    ai = sum(1 for r in rows if r["sized_by"] == "AI")
    approach = ("right-size on utilization +" + str(a["headroom_pct"]) + "% headroom" if a["sizing"] == "rightsize"
                else "match current specs")
    engine = (f"AI ({ai} of {len(rows)} servers sized by the model, {len(rows) - ai} by formula fallback)"
              if a["engine"] == "ai" else "formula")
    lic = (f"SQL Server: {a['sql_licence']}, RHEL: {a['rhel_licence']}, SUSE: {a['suse_licence']}, Windows: included")
    lines = [
        f"**Inventory:** {kind}, {len(rows)} servers sized ({skipped} skipped: templates/powered off). "
        f"Prod {prod}, non-prod {len(rows) - prod}. Region {a['region']}.",
        f"**Sizing:** {approach}; engine {engine}.  ",
        f"**Licences:** {lic}.",
        "",
        "| Environment | Instance type | OS / licence | Count | EBS gp3 per instance (GB) |",
        "|---|---|---|---|---|",
    ]
    for g in groups:
        lines.append(f"| {'Prod' if g['env'] == 'prod' else 'Non-prod'} | {g['instance_type']} | "
                     f"{LICENCE_LABEL.get(g['os'], g['os'])} | {g['count']} | {g['storage_per_instance']} |")
    lines += ["", "#### Per-server sizing", "",
              "| Server | Env | Current vCPU / RAM GB | CPU % / Mem % | AWS instance | Licence | Sized by | Why |",
              "|---|---|---|---|---|---|---|---|"]
    pct = lambda v: "-" if v is None else f"{round(v * 100)}"
    esc = lambda t: str(t).replace("|", "/").replace("\n", " ")
    for r in rows[:detail_limit]:
        lines.append(f"| {esc(r['name'])[:40]} | {'Prod' if r['env'] == 'prod' else 'Non-prod'} | "
                     f"{r['vcpu']} / {round(r['mem_gib'], 1)} | {pct(r.get('cpu_util'))} / {pct(r.get('mem_util'))} | "
                     f"{r['instance_type']} | {LICENCE_LABEL.get(r['licence'], r['licence'])} | {r['sized_by']} | {esc(r['reason'])} |")
    if len(rows) > detail_limit:
        lines.append(f"\n_{len(rows) - detail_limit} more servers not shown._")
    return "\n".join(lines)
