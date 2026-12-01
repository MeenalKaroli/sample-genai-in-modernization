"""AI mapping for non-server inventories (cloud bills, usage reports, any table).

1. plan(): Nova reads the digest + agreed assumptions and returns a structured AWS bill of materials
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
         "opensearch", "dynamodb", "lambda", "bedrock", "other"]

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
  Internet egress -> data_transfer (GB/month). Vertex AI / Gemini / Azure OpenAI -> bedrock ONLY if the user agreed,
  otherwise exclude.
- Exclude (list in "excluded" with reason and source cost) things with no AWS infrastructure equivalent or that
  the user asked to exclude: third-party marketplace subscriptions, support plans, Maps/Geocoding APIs,
  security subscriptions, credits/discounts, zero-cost lines.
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


def plan(bedrock, model_id, detail, answers, notes):
    prompt = (f"Agreed answers: {json.dumps(answers)}\nOther agreed assumptions / instructions: {notes or 'none'}\n\n"
              f"Current environment:\n{detail[:60000]}\n\nCall record_aws_plan now.")
    last_err = None
    for _ in range(2):
        try:
            r = bedrock.converse(modelId=model_id, system=[{"text": SYSTEM}],
                                 messages=[{"role": "user", "content": [{"text": prompt}]}],
                                 toolConfig={"tools": [TOOL], "toolChoice": {"any": {}}},
                                 inferenceConfig={"maxTokens": 10000, "temperature": 0.1})
            for b in r["output"]["message"]["content"]:
                tu = b.get("toolUse")
                if tu and tu.get("name") == "record_aws_plan":
                    p = tu.get("input") or {}
                    if isinstance(p, str):
                        p = json.loads(p)
                    p["items"] = [i for i in (p.get("items") or []) if isinstance(i, dict) and i.get("kind") in KINDS]
                    if p["items"]:
                        return p
            last_err = "model returned no plan items"
        except Exception as e:
            last_err = str(e)
            logger.warning("plan attempt failed: %s", e)
    raise ValueError(f"AI mapping failed: {last_err}")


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
