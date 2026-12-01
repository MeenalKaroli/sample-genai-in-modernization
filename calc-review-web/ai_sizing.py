"""AI sizing: the Bedrock model picks the AWS instance for each server and explains why.

Code only prepares the facts (parsed inventory, the allowed instance catalogue with relative prices,
the user's questionnaire answers) and validates the model's answer. Invalid or missing picks are left
out, so sizing.size_servers() falls back to the formula for those servers and labels them.
"""
import json
import logging
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger()

BATCH = 25
WORKERS = 4

SYSTEM = """You are a senior AWS migration architect sizing on-premises servers for Amazon EC2.
For EVERY server in the list, choose one instance type from the allowed catalogue and record it with the record_sizing tool.

How to size:
- Sizing approach "match": keep at least the current vCPU and RAM (choose the cheapest catalogue instance whose vCPU >= current vCPU and RAM >= current RAM), unless the server is clearly oversized for its role, in which case explain.
- Sizing approach "rightsize": use CPU % and memory % (peak utilisation) plus the stated headroom to work out the vCPU and RAM really needed, never below 25% of current and never above current. If a server has no utilisation data, keep its current specs.
- Choose the family by the needed RAM per vCPU: compute optimised (c, 2 GiB/vCPU), general purpose (m, 4 GiB/vCPU), memory optimised (r, 8 GiB/vCPU). Prefer the lowest $/hour that meets the need.
- Databases (SQL Server, Oracle, SAP, large caches) usually need memory: prefer r family when RAM per vCPU is high; never undersize database CPU in prod.
- Burstable t3 instances are allowed only for small non-production servers, and only if they are in the catalogue.
- Use the server name, OS and notes to understand its role (e.g. "SQL", "DB", "APP", "WEB", "DC", "FS").
- is_sql_server = true only for Microsoft SQL Server (not MySQL, PostgreSQL, MariaDB or NoSQL).
- reason: one short sentence (max 20 words) a customer can understand, e.g. "4 vCPU at 18% peak; 2 vCPU/8 GB covers it with 30% headroom".
Return one entry per server id. Do not skip servers. Use only instance types from the catalogue."""

TOOL = {"toolSpec": {
    "name": "record_sizing",
    "description": "Record the chosen EC2 instance for every server in this batch.",
    "inputSchema": {"json": {
        "type": "object",
        "properties": {"servers": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "id": {"type": "integer"},
                "instance_type": {"type": "string"},
                "target_vcpu": {"type": "number"},
                "target_ram_gb": {"type": "number"},
                "is_sql_server": {"type": "boolean"},
                "reason": {"type": "string"},
            },
            "required": ["id", "instance_type", "reason"],
        }}},
        "required": ["servers"],
    }},
}}


def _server_facts(i, s):
    pct = lambda v: None if v is None else round(v * 100)
    return {"id": i, "name": s["name"][:60], "env": s["env"], "os": (s.get("os_text") or s["os"])[:60],
            "notes": (s.get("notes") or "")[:100], "vcpu": s["vcpu"], "ram_gb": round(s["mem_gib"], 1),
            "cpu_peak_pct": pct(s.get("cpu_util")), "mem_peak_pct": pct(s.get("mem_util"))}


def _ask(bedrock, model_id, batch, a, catalog_text):
    rules = (f"Sizing approach: {a['sizing']}. Headroom: {a['headroom_pct']}%. "
             f"Burstable t3 for non-prod allowed: {a['burstable_nonprod']}.")
    servers_text = "\n".join(json.dumps(f) for f in batch)
    prompt = (f"{rules}\n\nAllowed catalogue (type, vCPU, RAM GiB, approx $/hour):\n{catalog_text}\n\n"
              f"Servers ({len(batch)}):\n{servers_text}\n\nCall record_sizing once with all {len(batch)} servers.")
    r = bedrock.converse(
        modelId=model_id, system=[{"text": SYSTEM}],
        messages=[{"role": "user", "content": [{"text": prompt}]}],
        toolConfig={"tools": [TOOL], "toolChoice": {"any": {}}},
        inferenceConfig={"maxTokens": 6000, "temperature": 0},
    )
    for block in r["output"]["message"]["content"]:
        tu = block.get("toolUse")
        if tu and tu.get("name") == "record_sizing":
            inp = tu.get("input") or {}
            if isinstance(inp, str):
                inp = json.loads(inp)
            return inp.get("servers") or []
    raise ValueError("model did not call record_sizing")


def _run_batch(bedrock, model_id, batch, a, catalog_text, valid_types, log):
    wanted = {f["id"] for f in batch}
    picks = {}
    for attempt in (1, 2):
        todo = [f for f in batch if f["id"] not in picks]
        if not todo:
            break
        try:
            for p in _ask(bedrock, model_id, todo, a, catalog_text):
                try:
                    sid = int(p.get("id"))
                except (TypeError, ValueError):
                    continue
                itype = str(p.get("instance_type") or "").strip().lower()
                if sid in wanted and itype in valid_types:
                    picks[sid] = {"instance_type": itype,
                                  "target_vcpu": p.get("target_vcpu"),
                                  "target_mem_gib": p.get("target_ram_gb"),
                                  "is_sql": bool(p.get("is_sql_server")),
                                  "reason": str(p.get("reason") or "")}
        except Exception as e:  # keep going; missing servers fall back to the formula
            logger.warning("AI sizing batch attempt %s failed: %s", attempt, e)
            log.append(f"AI sizing batch error: {str(e)[:200]}")
    return picks


def ai_size(bedrock, model_id, servers, a, catalog):
    """servers: eligible servers (same order as sizing.eligible_servers). Returns ({index: pick}, log)."""
    catalog_text = "\n".join(f"{c['type']}, {c['vcpu']}, {c['mem_gib']}, {c['usd_hr']}" for c in catalog)
    valid_types = {c["type"] for c in catalog}
    facts = [_server_facts(i, s) for i, s in enumerate(servers)]
    batches = [facts[i:i + BATCH] for i in range(0, len(facts), BATCH)]
    log, picks = [], {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for result in pool.map(lambda b: _run_batch(bedrock, model_id, b, a, catalog_text, valid_types, log), batches):
            picks.update(result)
    log.append(f"AI sized {len(picks)} of {len(servers)} servers")
    return picks, log
