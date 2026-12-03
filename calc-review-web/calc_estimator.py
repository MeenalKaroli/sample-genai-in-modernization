"""Create AWS Pricing Calculator estimates through the aws-samples Pricing Calculator MCP server.

Strategy (most reliable first):
  1. Deterministic build_estimate with the sized EC2/EBS groups (+ optional extras).
  2. Retry with 6th-generation instances (in case 7th gen is not offered in the region).
  3. Retry with EC2 only (drop extras).
  4. LLM fallback: the Bedrock model gets the MCP tools and the failed payload/error and fixes it.
"""
import asyncio
import json
import re
import logging
import os

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

logger = logging.getLogger()

MCP_SCRIPT = os.environ.get("CALC_MCP_SCRIPT", "/opt/calcmcp/node_modules/sample-aws-pricing-calculator-mcp/dist/mcp-server.js")
NODE_BIN = os.environ.get("NODE_BIN", "node")


def _server_params():
    env = {k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "AWS_REGION", "NODE_OPTIONS")}
    env.setdefault("HOME", "/tmp")
    return StdioServerParameters(command=NODE_BIN, args=[MCP_SCRIPT], env=env)


def _tool_text(result):
    parts = []
    for c in getattr(result, "content", []) or []:
        t = getattr(c, "text", None)
        if t:
            parts.append(t)
    return "\n".join(parts)


def _parse(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return {"raw": text}


async def _call(session, name, args):
    res = await session.call_tool(name, args)
    text = _tool_text(res)
    return bool(getattr(res, "is_error", getattr(res, "isError", False))), text


async def _agent_loop(session, bedrock, model_id, prompt, log, turns=14):
    """Give the model the MCP tools; returns (url, text, services_json_of_successful_build)."""
    listed = await session.list_tools()
    allowed = {"search_services", "get_service_fields", "validate_estimate", "build_estimate"}

    def _schema(t):
        sch = dict(getattr(t, "input_schema", None) or getattr(t, "inputSchema", None) or {"type": "object"})
        sch.pop("$schema", None)
        return sch
    tools = [{"toolSpec": {"name": t.name, "description": (t.description or "")[:4000], "inputSchema": {"json": _schema(t)}}}
             for t in listed.tools if t.name in allowed]
    messages = [{"role": "user", "content": [{"text": prompt}]}]
    for _ in range(turns):
        r = bedrock.converse(modelId=model_id, messages=messages, toolConfig={"tools": tools},
                             inferenceConfig={"maxTokens": 8000, "temperature": 0.1})
        msg = r["output"]["message"]
        messages.append(msg)
        if r.get("stopReason") != "tool_use":
            break
        results = []
        for block in msg["content"]:
            tu = block.get("toolUse")
            if not tu:
                continue
            args = tu.get("input") or {}
            is_err, text = await _call(session, tu["name"], args)
            log.append(f"agent:{tu['name']} -> {'error' if is_err else 'ok'}")
            if tu["name"] == "build_estimate" and not is_err:
                url = _parse(text).get("sharable_url")
                if url:
                    return url, text, args.get("services")
            results.append({"toolResult": {"toolUseId": tu["toolUseId"], "content": [{"text": text[:20000]}],
                                           **({"status": "error"} if is_err else {})}})
        messages.append({"role": "user", "content": results})
    return None, "agent could not produce a valid estimate", None


async def _agent_fix(session, bedrock, model_id, services, name, last_error, log):
    prompt = (
        "You are fixing an AWS Pricing Calculator estimate that failed to save. Use get_service_fields to check "
        "valid field IDs and values for the services that failed, then call build_estimate with a corrected "
        "services JSON. Keep every EC2 group (same instance counts, OS, storage and pricing intent); you may "
        "change field names/values, swap an instance type for the closest available one in the region, or drop "
        "a non-EC2 extra that cannot be fixed. selectedOS values may be guesses: look up the valid selectedOS options "
        "and keep the licence meaning shown in each description (e.g. 'Windows + SQL Standard', 'RHEL', 'SUSE'). "
        "Reply with only the sharable URL when done.\n\n"
        f"Estimate name: {name}\nLast error:\n{last_error[:6000]}\n\nIntended services JSON:\n{json.dumps(services)[:30000]}"
    )
    url, text, _ = await _agent_loop(session, bedrock, model_id, prompt, log)
    return url, text


ENTRY_TOOL = {"toolSpec": {
    "name": "record_entries",
    "description": "Record one calculator entry per pending item.",
    "inputSchema": {"json": {"type": "object", "properties": {"entries": {"type": "array", "items": {
        "type": "object",
        "properties": {"item_index": {"type": "integer"},
                       "service": {"type": "string", "description": "Calculator service key"},
                       "estimateFor": {"type": "string", "description": "Template id, if the fields list one"},
                       "config": {"type": "object", "description": "region, description and the field values"}},
        "required": ["item_index", "service", "config"]}}}, "required": ["entries"]}}}}


def _entries_for(bedrock, model_id, items, fields_text):
    """One model call: turn pending items of ONE calculator service into entries, using the live field list."""
    prompt = ("Create AWS Pricing Calculator entries for the items below. Use ONLY field IDs, units and option values "
              "from the field definitions (start from minimalConfig when given; numeric inputs are bare strings, "
              "quantity fields are {\"value\": \"<n>\", \"unit\": \"<unit id>\"} objects). Fill every quantity from the "
              "item's numbers (spec, storage_gb, data_gb_month, count), converted to the field's unit. Always set "
              "config.region and config.description (use the item's description). Call record_entries once.\n\n"
              f"ITEMS:\n{json.dumps(items)[:12000]}\n\nFIELD DEFINITIONS:\n{fields_text[:30000]}")
    r = bedrock.converse(modelId=model_id, messages=[{"role": "user", "content": [{"text": prompt}]}],
                         toolConfig={"tools": [ENTRY_TOOL], "toolChoice": {"any": {}}},
                         inferenceConfig={"maxTokens": 8000, "temperature": 0})
    for b in r["output"]["message"]["content"]:
        tu = b.get("toolUse")
        if tu and tu.get("name") == "record_entries":
            e = (tu.get("input") or {}).get("entries") or []
            return json.loads(e) if isinstance(e, str) else e
    return []


async def _fill_pending(session, bedrock, model_id, pending, log):
    """Pending items -> calculator entries. Items are grouped by calculator service; each group gets its own live
    field lookup and model call, so one hard service cannot stop the others."""
    by_code, unknown = {}, []
    for n, it in enumerate(pending):
        it = {**it, "item_index": n}
        (by_code.setdefault(it["calculator_service"], []) if it.get("calculator_service") else unknown).append(it)
    if unknown:     # let search_services find the key
        q = ", ".join(dict.fromkeys(f"{u['kind'].replace('_', ' ')}" for u in unknown))
        _, stext = await _call(session, "search_services", {"query": q})
        keys = re.findall(r'"(?:key|serviceCode|service)"\s*:\s*"([A-Za-z0-9]+)"', stext) or re.findall(r"`([A-Za-z0-9]+)`", stext)
        log.append(f"search for {q}: {keys[:10]}")
        by_code.setdefault("__search__", []).extend(unknown)
        search_text = stext
    jobs = []
    for code, items in by_code.items():
        if code == "__search__":
            jobs.append((items, "Search results (pick the right service key for each item, then use its fields):\n"
                         + search_text[:8000]))
            continue
        is_err, ftext = await _call(session, "get_service_fields", {"service": code})
        if is_err:
            log.append(f"fields {code}: error {ftext[:120]}")
        jobs.append((items, f"Service key: {code}\n{ftext}"))
    results = await asyncio.gather(*[asyncio.to_thread(_entries_for, bedrock, model_id, items, ftext)
                                     for items, ftext in jobs], return_exceptions=True)
    entries = []
    for (items, _), res in zip(jobs, results):
        if isinstance(res, Exception):
            log.append(f"fill {items[0].get('calculator_service') or 'search'} failed: {res}")
            continue
        idx = {it["item_index"]: it for it in items}
        for e in res:
            it = idx.get(e.get("item_index"))
            if not it or not isinstance(e.get("config"), dict):
                continue
            cfg = e["config"]
            cfg.setdefault("region", it.get("region"))
            cfg.setdefault("description", (it.get("description") or it["kind"])[:120])
            svc = {"service": e.get("service") or it.get("calculator_service"), "group": it.get("group"),
                   "instance": f"{it['kind']}-{it['item_index']}", "config": cfg}
            tmpl = e.get("estimateFor") or it.get("calculator_template")
            if tmpl:
                svc["estimateFor"] = tmpl
            entries.append(svc)
    log.append(f"pending: {len(pending)} items -> {len(entries)} entries")
    return entries


# ---------- deterministic repair from build_estimate validation errors ----------
_RE_OPTION = re.compile(r'Field "([^"]+)": "([^"]*)" is not a valid option\. Allowed: ([^\n]+)')
_RE_OBJECT = re.compile(r'Field "([^"]+)": expected \{ ?value, ?unit ?\} object(?: \(e\.g\. unit "([^"]+)"\))?')
_RE_TEMPLATE = re.compile(r'estimateFor "([^"]*)" is not a valid template for (\w+)\. Valid templates: ([^\n]+?)\.?\s*$', re.M)
_RE_UNKNOWN = re.compile(r'[Uu]nknown field[s]?:? "?([A-Za-z0-9_]+)"?')


def _svc_key(svc):
    return f"{svc.get('service')}:{svc['instance']}" if svc.get("instance") else svc.get("service")


def _issues(text):
    d = _parse(text)
    out = []
    if isinstance(d, dict):
        for it in d.get("issues") or []:
            if isinstance(it, dict) and it.get("error"):
                out.append((str(it.get("service") or ""), str(it["error"])))
    if not out and text:
        out.append(("", text))
    return out


def _matches(issue_key, svc):
    if not issue_key:
        return True
    return issue_key == _svc_key(svc) or issue_key == svc.get("service")


def _best_option(value, options):
    v = (value or "").lower()
    toks = [t for t in re.split(r"[^a-z0-9]+", v) if t]
    cands = [o for o in options if toks and all(t in o.lower() for t in toks)]
    if cands:
        return min(cands, key=len)
    import difflib
    close = difflib.get_close_matches(value, options, n=1, cutoff=0.3)
    return close[0] if close else options[0]


def auto_fix(services, error_text):
    """Apply fixes the validator spells out. A fix found for one entry is also applied to sibling entries of the
    same service that have the same wrong value. Returns (services, changed, failing_keys)."""
    services = json.loads(json.dumps(services))
    changed, failing = False, set()
    for key, err in _issues(error_text):
        failing.update(_svc_key(x) for x in services if _matches(key, x))
        code = key.split(":")[0]
        scope = [x for x in services if (not code or x.get("service") == code or _matches(key, x))]
        for svc in scope:
            cfg = svc.setdefault("config", {})
            for f, val, allowed in _RE_OPTION.findall(err):
                opts = [o.strip() for o in allowed.split(",") if o.strip()]
                if opts and f in cfg and str(cfg[f]) == val:
                    cfg[f], changed = _best_option(val, opts), True
            for f, unit in _RE_OBJECT.findall(err):
                if f in cfg and not isinstance(cfg[f], dict):
                    cfg[f] = {"value": str(cfg[f]), "unit": unit or "gb|NA"}
                    changed = True
            for bad, tcode, valid in _RE_TEMPLATE.findall(err):
                first = valid.split(",")[0].strip().rstrip(".")
                if svc.get("service") == tcode and first and svc.get("estimateFor", "") == bad:
                    svc["estimateFor"], changed = first, True
            if _matches(key, svc):
                for f in _RE_UNKNOWN.findall(err):
                    if f in cfg:
                        cfg.pop(f)
                        changed = True
    return services, changed, failing


async def robust_build(session, services, name, bedrock, model_id, log, label="build"):
    """build -> deterministic fixes (x3) -> AI repair -> drop still-failing entries. Returns (url, dropped, error)."""
    async def build(svcs):
        is_err, text = await _call(session, "build_estimate", {"services": json.dumps(svcs), "name": name})
        d = _parse(text)
        return (d.get("sharable_url") if isinstance(d, dict) and not is_err else None), text

    url, text = await build(services)
    log.append(f"{label}: {'ok' if url else 'failed'}")
    for rnd in range(3):
        if url:
            return url, [], ""
        services, changed, _ = auto_fix(services, text)
        if not changed:
            break
        url, text = await build(services)
        log.append(f"{label} auto-fix {rnd + 1}: {'ok' if url else 'failed'}")
    if url:
        return url, [], ""
    if bedrock is not None:
        try:
            aurl, _ = await _agent_fix(session, bedrock, model_id, services, name, text, log)
            if aurl:
                return aurl, [], ""
        except Exception as e:
            logger.exception("AI repair failed")
            log.append(f"AI repair failed: {e}")
    # simplify before dropping: databases whose Reserved pricing fields were rejected -> On-Demand
    _, _, failing = auto_fix(services, text)
    simplified = []
    for svc in services:
        rows = ((svc.get("config") or {}).get("columnFormIPM") or {}).get("value") or []
        if _svc_key(svc) in failing and rows and isinstance(rows[0], dict) and \
                (rows[0].get("TermType") or {}).get("value") == "Reserved":
            rows[0]["TermType"] = {"value": "OnDemand"}
            rows[0].pop("LeaseContractLength", None)
            rows[0].pop("PurchaseOption", None)
            simplified.append((svc.get("config") or {}).get("description") or _svc_key(svc))
    if simplified:
        url, text = await build(services)
        log.append(f"{label} with {len(simplified)} database(s) moved to On-Demand: {'ok' if url else 'failed'}")
        log.append("NOTE: Reserved pricing was rejected by the calculator for: " + "; ".join(simplified)
                   + " - priced On-Demand; set Reserved manually in the calculator.")
        if url:
            return url, [], ""
        _, _, failing = auto_fix(services, text)
    # last resort: drop the entries that still fail, keep the rest
    keep = [s for s in services if _svc_key(s) not in failing]
    dropped = [s for s in services if _svc_key(s) in failing]
    if keep and dropped:
        url, text2 = await build(keep)
        log.append(f"{label} without {len(dropped)} failing entries: {'ok' if url else 'failed'}")
        if url:
            return url, dropped, ""
        text = text2
    return None, [], text


# Our licence keys -> best guess calculator values, used only if live discovery fails.
OS_FALLBACK = {"linux": "linux", "windows": "windows", "rhel": "rhel", "suse": "suse",
               "windows-sql-standard": "windowsSqlStandard", "windows-sql-enterprise": "windowsSqlEnterprise",
               "windows-sql-web": "windowsSqlWeb"}
_OS_RULES = {  # (must contain all, must contain none) on "value label" lower-case
    "linux": ((["linux"], ["red hat", "rhel", "suse", "sles", "sql", "pro", "high availability", r"\bsap\b", "byol"])),
    "windows": ((["windows"], ["sql", "byol", "bring"])),
    "rhel": ((["red hat|rhel"], ["sql", "high availability", r"\bha\b", "sap", "byol"])),
    "suse": ((["suse|sles"], ["sap", "byol"])),
    "windows-sql-standard": ((["windows", "sql", "standard|std"], ["byol"])),
    "windows-sql-enterprise": ((["windows", "sql", "enterprise|ent"], ["byol"])),
    "windows-sql-web": ((["windows", "sql", "web"], ["byol"])),
}


def _find_field_options(obj, field="selectedOS"):
    """Walk get_service_fields JSON and return [(value, label)] for the field."""
    if isinstance(obj, dict):
        if field in (obj.get("id"), obj.get("fieldId"), obj.get("field"), obj.get("name"), obj.get("key")):
            for k in ("options", "values", "enum", "validValues", "choices"):
                opts = obj.get(k)
                if isinstance(opts, list) and opts:
                    out = []
                    for o in opts:
                        if isinstance(o, dict):
                            v = o.get("value", o.get("id", o.get("key", o.get("name"))))
                            out.append((str(v), str(o.get("label", o.get("displayName", o.get("name", v))))))
                        else:
                            out.append((str(o), str(o)))
                    return out
        for v in obj.values():
            r = _find_field_options(v, field)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find_field_options(v, field)
            if r:
                return r
    return None


def resolve_os_map(fields_text):
    """Map our licence keys to the calculator's selectedOS values using the live field options."""
    import re
    opts = _find_field_options(_parse(fields_text)) or []
    mapping = {}
    for key, (must, never) in _OS_RULES.items():
        best = None
        for value, label in opts:
            t = f" {value} {label} ".lower()
            if all(re.search(m, t) for m in must) and not any(re.search(n, t) for n in never):
                if best is None or len(t) < len(best[1]):      # shortest = plainest option
                    best = (value, t)
        if best:
            mapping[key] = best[0]
    return mapping, len(opts)


def _apply_os(attempts, os_map):
    out = []
    for label, services in attempts:
        new = []
        for svc in services:
            svc = json.loads(json.dumps(svc))
            cfg = svc.get("config") or {}
            if svc.get("service") == "ec2Enhancement" and cfg.get("selectedOS"):
                key = cfg["selectedOS"]
                cfg["selectedOS"] = os_map.get(key) or OS_FALLBACK.get(key, key)
            new.append(svc)
        out.append((label, new))
    return out


async def _build(attempts, name, bedrock, model_id):
    log = []
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            try:
                is_err, ftext = await _call(session, "get_service_fields", {"service": "ec2Enhancement"})
                os_map, n = ({}, 0) if is_err else resolve_os_map(ftext)
                log.append(f"OS options found: {n}; mapped {os_map}")
                if n == 0:
                    logger.warning("selectedOS options not found; fields head: %s", ftext[:1500])
            except Exception as e:
                os_map = {}
                log.append(f"OS discovery failed: {e}")
            attempts = _apply_os(attempts, os_map)
            last_error = ""
            for label, services in attempts:
                url, dropped, err = await robust_build(session, services, name, bedrock, model_id, log, label)
                if url:
                    return {"url": url, "attempt": label, "log": log,
                            "dropped": [s.get("config", {}).get("description") or _svc_key(s) for s in dropped]}
                last_error = err
                bedrock = None   # AI repair only on the first attempt; later attempts are deterministic
            return {"url": None, "error": last_error[:3000], "log": log}


async def _build_generic(services, pending, name, bedrock, model_id):
    log = []
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            try:
                is_err, ftext = await _call(session, "get_service_fields", {"service": "ec2Enhancement"})
                os_map, n = ({}, 0) if is_err else resolve_os_map(ftext)
            except Exception:
                os_map = {}
            services = _apply_os([("plan", services)], os_map)[0][1]
            base_url, base_err, dropped = None, "", []
            if services:
                base_url, dropped, base_err = await robust_build(session, services, name, bedrock, model_id, log, "core")
                if dropped:
                    drop_keys = {_svc_key(d) for d in dropped}
                    services = [x for x in services if _svc_key(x) not in drop_keys]
            if pending:
                try:
                    extra = await _fill_pending(session, bedrock, model_id, pending, log)
                except Exception as e:
                    logger.exception("fill pending failed")
                    extra = []
                    log.append(f"fill pending failed: {e}")
                if extra:
                    url, dropped2, _ = await robust_build(session, services + extra, name, None, model_id, log, "with-pending")
                    if url:
                        dk = {_svc_key(d) for d in dropped2}
                        added = [x for x in extra if _svc_key(x) not in dk]
                        added_ids = {x["instance"] for x in added}
                        missing = [p.get("description") or p.get("kind") for n, p in enumerate(pending)
                                   if f"{p['kind']}-{n}" not in added_ids]
                        return {"url": url, "attempt": "with-pending", "log": log, "added_pending": not missing,
                                "not_added": missing, "service_count": len(services) + len(added),
                                "dropped": [d.get("config", {}).get("description") or _svc_key(d) for d in dropped + dropped2]}
            if base_url:
                return {"url": base_url, "attempt": "core", "log": log, "added_pending": not pending,
                        "dropped": [d.get("config", {}).get("description") or _svc_key(d) for d in dropped]}
            return {"url": None, "error": (base_err or "no services could be built")[:3000], "log": log}


def create_estimate_generic(services, pending, name, bedrock, model_id):
    return asyncio.run(_build_generic(services, pending, name, bedrock, model_id))


def create_estimate(attempts, name, bedrock=None, model_id=None):
    """attempts: list of (label, services). Returns {"url"|None, "attempt", "log", "error"?}."""
    return asyncio.run(_build(attempts, name, bedrock, model_id))
