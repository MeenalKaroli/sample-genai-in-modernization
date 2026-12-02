"""AI mapping for non-server inventories (cloud bills, usage reports, any table).

1. plan(): the model reads the digest + agreed assumptions and returns a structured AWS bill of materials
   (record_aws_plan tool). Code never invents numbers; the model explains each mapping.
2. to_services(): code converts plan items it knows how to express (EC2, EBS, S3, ALB, NAT, data transfer,
   RDS PostgreSQL/MySQL) into Pricing Calculator MCP entries. Everything else is returned as "pending"
   and added by the MCP agent (calc_estimator) using live service field definitions.
"""
import json
import logging

import sizing

logger = logging.getLogger()

KINDS = ["ec2", "ebs", "s3", "alb", "nat", "data_transfer", "rds_postgresql", "rds_mysql", "aurora_postgresql",
         "aurora_mysql", "elasticache_redis", "msk", "efs", "eks", "emr", "cloudwatch_logs", "vpn", "waf",
         "opensearch", "dynamodb", "lambda", "bedrock", "redshift", "athena", "glue", "kinesis", "cloudfront",
         "route53", "ecs_fargate", "api_gateway", "sqs", "sns", "step_functions", "secrets_manager", "backup",
         "fsx", "workspaces", "directory_service", "other"]
from digest import TABLE_HEADER
CHUNK = 40

SYSTEM = """You are a senior AWS migration architect. You receive a summary of a customer's current environment
(a cloud bill such as GCP/Azure/AWS, a usage report, an application/database list, any other inventory) and/or a
requirement typed by the user in chat, plus the assumptions agreed with the user. For a typed requirement, the stated
quantities and sizes ARE the target: map each item directly (e.g. "40 Linux VMs 8 vCPU/32 GB" -> 40 x m7i.2xlarge). Produce the AWS target bill of materials by calling record_aws_plan once.

Rules:
- Map like-for-like to the closest AWS service. Typical mappings:
  GCP Compute Engine / Azure VMs -> ec2 (vCPU = core-hours / 730, RAM GiB = GiB-hours / 730; group into a few
  instance types, e.g. m7i/c7i/r7i or Graviton m7g/c7g/r7g if the user agreed; spot/preemptible -> pricing "spot";
  committed use / reserved -> Savings Plans per the user's choice).
  GKE / AKS -> eks (cluster fee) + the node VMs as ec2. Dataproc / HDInsight -> emr (+ ec2 nodes).
  Persistent Disk / Managed Disks -> ebs (gp3). Cloud Storage / Blob -> s3. Filestore / Azure Files -> efs.
  Cloud SQL / Azure Database for PostgreSQL|MySQL -> rds_postgresql | rds_mysql (Multi-AZ when source is regional/HA).
  Memorystore / Azure Cache for Redis -> elasticache_redis. Managed Kafka / Event Hubs Kafka -> msk.
  Cloud Logging / Log Analytics -> cloudwatch_logs (GB ingested/stored). Cloud NAT -> nat. Cloud Load Balancing /
  App Gateway -> alb. Cloud VPN -> vpn. Cloud Armor / Azure WAF -> waf. Spanner -> aurora_postgresql or dynamodb (say which).
  BigQuery -> redshift (Redshift Serverless RPU-hours or provisioned nodes) or athena + s3 (say which).
  Dataflow / Data Fusion -> glue. Pub/Sub -> sqs/sns or kinesis. Cloud Run / Cloud Functions -> ecs_fargate / lambda.
  Cloud CDN -> cloudfront. Cloud DNS -> route53. API Gateway / Apigee -> api_gateway. Secret Manager -> secrets_manager.
  Internet egress -> data_transfer (GB/month). Vertex AI / Gemini / Azure OpenAI -> bedrock ONLY if the user agreed,
  otherwise exclude.
- Exclude (list in "excluded" with reason and source cost) things with no AWS infrastructure equivalent or that
  the user asked to exclude: third-party marketplace subscriptions, support plans, Maps/Geocoding APIs,
  security subscriptions, credits/discounts, zero-cost lines.
- Bills: use the MONTHLY figures and the 'monthly avg capacity' column (never period totals). Put each item in the
  AWS region matching its source region column (e.g. Mumbai -> ap-south-1, Americas / US / us-central1 -> us-east-1)
  unless the user chose one region for everything.
- Quantities must come from the source data (show the arithmetic in "assumption", e.g. "147,882 core-h / 730 = 203 vCPU
  -> 26 x m7i.2xlarge"). Apply the user's headroom/right-sizing choice. Keep the plan to at most ~30 items by grouping.
- region = the AWS target region the user chose (unless an item clearly runs in another region, e.g. a US workload).
- Put the source monthly cost of what each item replaces in source_monthly_cost (source currency).
- For kinds without dedicated fields (elasticache_redis, msk, efs, eks, emr, cloudwatch_logs, vpn, waf, opensearch,
  dynamodb, lambda, bedrock, aurora_*, other) write the full sizing in "spec" (node type and count, GB, hours, requests...).
"""

ITEM = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": KINDS},
        "description": {"type": "string", "description": "Short label shown in the calculator"},
        "region": {"type": "string"},
        "instance_type": {"type": "string", "description": "EC2/RDS/cache instance type, e.g. m7i.2xlarge or db.r6g.xlarge"},
        "count": {"type": "number", "description": "Number of instances / nodes / load balancers / gateways"},
        "os": {"type": "string", "enum": ["linux", "windows", "rhel", "suse"]},
        "pricing": {"type": "string", "enum": ["ondemand", "spot", "computeSavings1yr", "computeSavings3yr",
                                               "instanceSavings1yr", "instanceSavings3yr"]},
        "utilization_pct": {"type": "number", "description": "% of month running (100 = 24/7)"},
        "storage_gb": {"type": "number"},
        "multi_az": {"type": "boolean"},
        "data_gb_month": {"type": "number", "description": "GB per month (data processed / transferred / ingested)"},
        "spec": {"type": "string"},
        "source_items": {"type": "string", "description": "Which source lines this replaces"},
        "source_monthly_cost": {"type": "number"},
        "assumption": {"type": "string", "description": "Arithmetic and reasoning, one or two sentences"},
    },
    "required": ["kind", "description", "region", "assumption"],
}

TOOL = {"toolSpec": {
    "name": "record_aws_plan",
    "description": "Record the AWS target bill of materials.",
    "inputSchema": {"json": {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": ITEM},
            "excluded": {"type": "array", "items": {"type": "object", "properties": {
                "item": {"type": "string"}, "reason": {"type": "string"},
                "source_monthly_cost": {"type": "number"}}, "required": ["item", "reason"]}},
            "assumptions": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["items"],
    }},
}}


def _clean_items(p):
    """Keep every item: unknown kinds become 'other' (original kind kept in spec) instead of being dropped."""
    items = p.get("items") or []
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except ValueError:
            items = []
    out = []
    for i in items if isinstance(items, list) else []:
        if not isinstance(i, dict):
            continue
        k = str(i.get("kind") or "other").strip().lower().replace(" ", "_").replace("-", "_")
        if k not in KINDS:
            i["spec"] = f"{k}: {i.get('spec') or ''}".strip()
            k = "other"
        i["kind"] = k
        i.setdefault("description", k)
        i.setdefault("region", "")
        i.setdefault("assumption", "")
        out.append(i)
    p["items"] = out
    for key in ("excluded", "assumptions"):
        if not isinstance(p.get(key), list):
            p[key] = []
    return p


def _plan_once(bedrock, model_id, prompt, max_tokens):
    r = bedrock.converse(modelId=model_id, system=[{"text": SYSTEM}],
                         messages=[{"role": "user", "content": [{"text": prompt}]}],
                         toolConfig={"tools": [TOOL], "toolChoice": {"any": {}}},
                         inferenceConfig={"maxTokens": max_tokens, "temperature": 0.1})
    stop = r.get("stopReason")
    for b in r["output"]["message"]["content"]:
        tu = b.get("toolUse")
        if tu and tu.get("name") == "record_aws_plan":
            p = tu.get("input") or {}
            if isinstance(p, str):
                p = json.loads(p)
            return _clean_items(p), stop
    text = " ".join(b.get("text", "") for b in r["output"]["message"]["content"])[:300]
    raise ValueError(f"no record_aws_plan call (stop={stop}; text={text!r})")


def _plan_part(bedrock, model_id, header, lines, answers, notes, part_label, depth=0):
    """Plan one slice of the source lines; on failure split it in half and retry."""
    prompt = (f"Agreed answers: {json.dumps(answers)}\nOther agreed assumptions / instructions: {notes or 'none'}\n\n"
              f"Current environment:\n{header}\n" + ("\n".join(lines) if lines else "") +
              (f"\n\nThis is {part_label} of the source lines. Map ONLY the lines listed above; other lines are planned "
               "separately, so do not add items for them. Group lines into as few items as sensible."
               if part_label else "") + "\n\nCall record_aws_plan now.")
    err = None
    for attempt in range(2):
        try:
            p, stop = _plan_once(bedrock, model_id, prompt, 10000)
            if p["items"] or p["excluded"]:
                return p
            err = f"empty plan (stop={stop})"
        except Exception as e:
            err = str(e)
        logger.warning("plan %s attempt %s failed: %s", part_label or "all", attempt + 1, err)
    if len(lines) > 8 and depth < 2 and "max_tokens" in (err or ""):      # only split when the answer ran out of space
        mid = len(lines) // 2
        a = _plan_part(bedrock, model_id, header, lines[:mid], answers, notes, (part_label or "part") + "a", depth + 1)
        b = _plan_part(bedrock, model_id, header, lines[mid:], answers, notes, (part_label or "part") + "b", depth + 1)
        return {"items": a["items"] + b["items"], "excluded": a["excluded"] + b["excluded"],
                "assumptions": a["assumptions"] + b["assumptions"]}
    # last resort: never fail the whole estimate because of a few lines
    return {"items": [], "assumptions": [],
            "excluded": [{"item": ln.split("|")[0].strip() + " - " + (ln.split("|")[1].strip() if "|" in ln else ""),
                          "reason": f"AI could not map this line automatically ({err}); add manually",
                          "source_monthly_cost": _n((ln.split("|") + [""] * 8)[7].replace(",", ""))} for ln in lines]
            or [{"item": "requirement", "reason": f"AI could not map ({err})", "source_monthly_cost": 0}]}


def plan(bedrock, model_id, detail, answers, notes):
    """Large bills are planned in slices (in parallel) so the model never runs out of output space."""
    from concurrent.futures import ThreadPoolExecutor
    detail = detail[:120000]
    if TABLE_HEADER in detail:
        head, rows = detail.split(TABLE_HEADER, 1)
        header = head + TABLE_HEADER
        lines = [ln for ln in rows.splitlines() if ln.strip()]
    else:
        header, lines = detail, []
    if len(lines) <= CHUNK:
        p = _plan_part(bedrock, model_id, header, lines, answers, notes, "")
    else:
        parts = [lines[i:i + CHUNK] for i in range(0, len(lines), CHUNK)]
        labels = [f"part {n + 1} of {len(parts)}" for n in range(len(parts))]
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda x: _plan_part(bedrock, model_id, header, x[0], answers, notes, x[1]),
                                    zip(parts, labels)))
        p = {"items": [i for r in results for i in r["items"]],
             "excluded": [e for r in results for e in r["excluded"]],
             "assumptions": list(dict.fromkeys(a for r in results for a in r["assumptions"]))}
    if not p["items"]:
        raise ValueError("AI mapping produced no AWS services. Please try again, or describe the target services in chat.")
    return p


def _n(v, default=0):
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _rds(i, code, template, region, desc):
    return {"service": code, "estimateFor": template, "group": "Databases", "config": {
        "region": region, "description": desc,
        "columnFormIPM": {"value": [{
            "Number of Nodes": {"value": str(max(1, int(_n(i.get("count"), 1))))},
            "Instance Type": {"value": i.get("instance_type") or "db.r6g.large"},
            "Deployment Option": {"value": "Multi-AZ" if i.get("multi_az") else "Single-AZ"},
            "TermType": {"value": "OnDemand"},
            "undefined": {"value": {"unit": str(int(_n(i.get("utilization_pct"), 100))), "selectedId": "%Utilized/Month"}}}]},
        ("storageVolume" if code == "amazonRDSPostgreSQLDB" else "storageType"): "General Purpose-GP3",
        "storageAmount": {"value": str(int(max(20, _n(i.get("storage_gb"), 100)))), "unit": "gb|NA"}}}


def to_services(p, default_region):
    """Returns (services, pending_items)."""
    services, pending = [], []
    for n, i in enumerate(p.get("items") or [], start=1):
        k = i["kind"]
        region = (i.get("region") or default_region).strip()
        desc = (i.get("description") or k)[:120]
        try:
            if k == "ec2" and i.get("instance_type"):
                cfg = {"region": region, "description": desc, "instanceType": i["instance_type"],
                       "workload": max(1, int(round(_n(i.get("count"), 1)))), "selectedOS": i.get("os") or "linux",
                       "tenancy": "shared",
                       "pricingStrategy": "spot" if i.get("pricing") == "spot" else sizing.PRICING.get(i.get("pricing") or "ondemand", "ondemand"),
                       "storageType": "Storage General Purpose gp3 GB Mo",
                       "storageAmount": {"value": str(int(max(8, _n(i.get("storage_gb"), 30)))), "unit": "gb|NA"}}
                u = _n(i.get("utilization_pct"), 100)
                if 0 < u < 100:
                    cfg["utilization"] = str(int(u))
                services.append({"service": "ec2Enhancement", "group": "Compute", "instance": f"ec2-{n}", "config": cfg})
            elif k == "ebs":
                services.append({"service": "amazonElasticBlockStore", "estimateFor": "elasticBlockStore", "group": "Storage",
                                 "config": {"region": region, "description": desc, "numberOfInstances": "1",
                                            "durationOfInstanceRuns": {"value": "730", "unit": "hours"},
                                            "storageType": "Storage General Purpose gp3 GB Mo",
                                            "storageAmount": {"value": str(int(max(1, _n(i.get("storage_gb"), 100)))), "unit": "gb|NA"},
                                            "gp3Iops": "3000", "gp3Throughput": {"value": "125", "unit": "mbps"},
                                            "snapshotFrequency": "0"}})
            elif k == "s3":
                services.append({"service": "amazonS3Standard", "estimateFor": "s3Standard", "group": "Storage", "config": {
                    "region": region, "description": desc,
                    "s3StandardStorageSize": {"value": str(int(max(1, _n(i.get("storage_gb"), 100)))), "unit": "gb|month"}}})
            elif k == "alb":
                services.append({"service": "applicationLoadBalancer", "group": "Networking", "config": {
                    "region": region, "description": desc,
                    "numberOfApplicationLoadBalancers": str(max(1, int(_n(i.get("count"), 1)))),
                    "sizeOfDataProcessedForEC2InstanceAndIPAddressTargets": {
                        "value": str(round(max(0.1, _n(i.get("data_gb_month"), 730) / 730), 2)), "unit": "gb|hour"}}})
            elif k == "nat":
                services.append({"service": "networkAddressTranslationNatGatewayVpc", "group": "Networking", "config": {
                    "region": region, "description": desc,
                    "regionalNatGatewayCount": str(max(1, int(_n(i.get("count"), 1)))), "regionalNatGatewayAzCount": "2",
                    "regionalNatGatewayDataProcessed": {"value": str(int(_n(i.get("data_gb_month"), 100))), "unit": "gb|month"},
                    "numberOfGateways": "0", "dataProcessedPerNATGateway": {"value": "0", "unit": "gb|month"}}})
            elif k == "data_transfer":
                services.append({"service": "aWSDataTransfer", "estimateFor": "awsDatatransfer", "group": "Networking", "config": {
                    "region": region, "description": desc, "dataTransfer": {"value": [
                        {"entryType": "INBOUND", "value": "0", "unit": "gb_month", "fromRegion": "External"},
                        {"entryType": "OUTBOUND", "value": str(int(_n(i.get("data_gb_month"), 0))), "unit": "gb_month", "toRegion": "External"},
                        {"entryType": "INTRA_REGION", "value": "0", "unit": "gb_month"}]}}})
            elif k == "rds_postgresql":
                services.append(_rds(i, "amazonRDSPostgreSQLDB", "rdsForPostgreSQL", region, desc))
            elif k == "rds_mysql":
                services.append(_rds(i, "amazonRDSMySQLDB", "mySQLDB", region, desc))
            else:
                pending.append(i)
        except Exception as e:      # malformed item -> let the agent handle it
            logger.warning("convert %s failed: %s", k, e)
            pending.append(i)
    return services, pending


def mapping_markdown(p, digest_summary, currency, built_note=""):
    cur = currency or ""
    first = digest_summary.splitlines()[0]
    lines = ["**" + (first if first.lower().startswith("source") else "Source: " + first) + "**", "",
             "| # | AWS service | What | Qty / size | Pricing | Replaces | Source cost / month | How it was sized |",
             "|---|---|---|---|---|---|---|---|"]
    esc = lambda t: str(t or "").replace("|", "/").replace("\n", " ")
    tot = 0.0
    for n, i in enumerate(p.get("items") or [], start=1):
        qty = " ".join(x for x in [
            f"{int(_n(i.get('count')))} x {i.get('instance_type')}" if i.get("instance_type") else "",
            f"{int(_n(i.get('storage_gb')))} GB" if i.get("storage_gb") else "",
            f"{int(_n(i.get('data_gb_month')))} GB/mo" if i.get("data_gb_month") else "",
            "Multi-AZ" if i.get("multi_az") else "", esc(i.get("spec"))[:80] if not i.get("instance_type") else ""] if x)
        c = _n(i.get("source_monthly_cost"))
        tot += c
        lines.append(f"| {n} | {i['kind']} | {esc(i.get('description'))} | {qty or '-'} | {i.get('pricing') or '-'} | "
                     f"{esc(i.get('source_items'))[:90]} | {cur}{c:,.0f} | {esc(i.get('assumption'))[:200]} |")
    lines.append(f"\n**Source cost covered by the AWS plan:** {cur}{tot:,.0f} per month.")
    ex = p.get("excluded") or []
    if ex:
        lines += ["", "**Excluded from the AWS estimate**", "", "| Item | Reason | Source cost / month |", "|---|---|---|"]
        for e in ex:
            lines.append(f"| {esc(e.get('item'))} | {esc(e.get('reason'))} | {cur}{_n(e.get('source_monthly_cost')):,.0f} |")
    if p.get("assumptions"):
        lines += ["", "**Assumptions**", ""] + [f"- {esc(a)}" for a in p["assumptions"]]
    if built_note:
        lines += ["", built_note]
    return "\n".join(lines)
