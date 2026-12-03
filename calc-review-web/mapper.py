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

RDS_PRICING_KEYS = ("ondemand", "ri_1yr_no_upfront", "ri_1yr_partial_upfront", "ri_1yr_all_upfront",
                    "ri_3yr_partial_upfront", "ri_3yr_all_upfront")
KINDS = ["ec2", "ebs", "s3", "alb", "nat", "data_transfer", "rds_postgresql", "rds_mysql", "aurora_postgresql",
         "aurora_mysql", "elasticache_redis", "msk", "efs", "eks", "emr", "cloudwatch_logs", "vpn", "waf",
         "opensearch", "dynamodb", "lambda", "bedrock", "redshift", "athena", "glue", "kinesis", "cloudfront",
         "route53", "ecs_fargate", "api_gateway", "sqs", "sns", "step_functions", "secrets_manager", "backup",
         "fsx", "workspaces", "directory_service", "rds_sqlserver", "rds_oracle", "rds_mariadb", "documentdb", "ecr", "firehose", "kms", "prometheus", "public_ipv4", "other"]

# Calculator groups (same layout as a hand-built MAP estimate)
G_COMPUTE, G_DB, G_ANALYTICS, G_STORAGE, G_NET, G_MON = (
    "1. Compute and Containers", "2. Database", "3. Analytics", "4. Storage", "5. Networking and Security",
    "6. Monitoring and Management")
GROUP_OF = {**{k: G_COMPUTE for k in ("ec2", "ebs", "eks", "ecs_fargate", "lambda", "ecr", "emr")},
            **{k: G_DB for k in ("rds_postgresql", "rds_mysql", "rds_sqlserver", "rds_oracle", "rds_mariadb", "documentdb",
                                 "aurora_postgresql", "aurora_mysql",
                                 "elasticache_redis", "dynamodb", "opensearch")},
            **{k: G_ANALYTICS for k in ("athena", "firehose", "redshift", "glue", "kinesis", "msk", "bedrock")},
            **{k: G_STORAGE for k in ("s3", "efs", "fsx", "backup")},
            **{k: G_NET for k in ("alb", "nat", "data_transfer", "waf", "vpn", "cloudfront", "route53",
                                  "secrets_manager", "kms", "public_ipv4", "api_gateway", "directory_service")},
            **{k: G_MON for k in ("cloudwatch_logs", "prometheus")}}

# Calculator service key + template for kinds the MCP agent fills from live field definitions
SERVICE_HINT = {
    "lambda": ("aWSLambda", "lambdaWithFreeTier"), "ecs_fargate": ("awsFargate", "template"),
    "eks": ("awsEks", "Amazon EKS"), "ecr": ("amazonElasticContainerRegistry", "template_0"),
    "athena": ("amazonAthena", "Athena"), "firehose": ("amazonKinesisFirehose", "KinesisDataFirehose"),
    "waf": ("awsWebApplicationFirewall", "awsWaf"), "secrets_manager": ("awsSecretsManager", "awssecretsmanager"),
    "kms": ("awsKeyManagementService", "kms"), "route53": ("amazonRoute53", "Route53"),
    "cloudwatch_logs": ("amazonCloudWatch", "CloudWatch"),
    "prometheus": ("amazonManagedServiceForPrometheus", "prometheusSimple"),
    "public_ipv4": ("publicIpv4Address", "ipv4publicaddress"),
    "s3_standard_ia": ("amazonS3StandardInfrequentAccess", "s3StandardInfrequentAccess"),
    "s3_glacier_deep_archive": ("amazonS3GlacierDeepArhive", "s3GlacierDeepArhive"),
    "s3_glacier_instant_retrieval": ("", ""), "s3_glacier_flexible_retrieval": ("", ""),
    "aurora_postgresql": ("amazonAuroraPostgreSQLCompatibleDB", ""), "aurora_mysql": ("amazonAuroraMySQLCompatibleDB", ""),
    "elasticache_redis": ("amazonElastiCache", ""), "efs": ("amazonElasticFileSystem", ""),
    "sqs": ("amazonSimpleQueueService", ""), "sns": ("amazonSimpleNotificationService", ""),
    "cloudfront": ("amazonCloudFront", ""), "api_gateway": ("amazonApiGateway", ""),
    "step_functions": ("awsStepFunctions", ""), "dynamodb": ("amazonDynamoDB", ""),
    "rds_sqlserver": ("amazonRDSForSQLServer", ""), "rds_oracle": ("", ""), "rds_mariadb": ("", ""),
    "documentdb": ("", ""), "opensearch": ("amazonElasticsearchService", ""), "glue": ("", ""), "msk": ("", ""),
}
from digest import TABLE_HEADER
CHUNK = 40

SYSTEM = """You are a senior AWS migration architect. You receive a summary of a customer's current environment - ANY
format: a GCP / Azure / AWS / Oracle Cloud / other cloud bill or cost export, a usage report, a server / VM list, an
application or database list, a CMDB export, any table - and/or a requirement typed by the user in chat, plus the
assumptions agreed with the user. For a typed requirement, the stated quantities and sizes ARE the target: map each item
directly (e.g. "40 Linux VMs 8 vCPU/32 GB" -> 40 x m6a.2xlarge). Produce the AWS target bill of materials by calling
record_aws_plan once.

HOW TO MAP (applies to every source):
1. Classify each source line by WHAT IT IS, not by vendor name: virtual machines/compute, container platform,
   serverless functions, container apps/PaaS web apps, block disks, file shares, object storage (by access tier),
   relational database (engine), NoSQL/cache, data warehouse/analytics, streaming/queues, load balancing, NAT,
   data transfer (internet / cross-region / cross-zone), IP addresses, DNS, CDN, firewall/WAF, keys/secrets,
   logging/monitoring, backup, AI, support/licences/marketplace.
2. Size from USAGE, never from cost. Convert units to monthly averages: hours / 730 = average running count;
   core-, vCPU-, OCPU- or ECPU-hours / 730 = average cores (1 OCPU = 2 vCPU, 1 ECPU ~ 1 vCPU); GiB-hours / 730 =
   average RAM; GB-month = average GB stored; requests / GB per month as given. If a line names an instance size
   (D8s v5, n2-standard-8, m5.2xlarge, 8 vCPU/32 GB) use its vCPU/RAM. If only cost is known, say so in the assumption
   and size conservatively.
3. CONSOLIDATE: one item per AWS service + region + size (or storage class / transfer type). Add up every source line
   that lands on the same AWS resource (all disk types of a region -> one ebs item; all object storage of one tier in
   a region -> one s3 item; all internet egress of a region -> one data_transfer item). Never make tiny separate items.
4. NEVER DOUBLE COUNT: each source line maps to exactly one AWS item. vCPU + RAM + storage lines of one database or
   VM group = one item. Backups/snapshots that a managed AWS service includes (RDS automated backups up to the DB size)
   are not added again. Do not map the same database or storage twice from two lines.
5. Right-size: EC2 family from the RAM:vCPU ratio (~4 GiB/vCPU -> m, ~8 -> r, ~2 -> c) in answers.instance_family
   (amd = m6a/r6a/c6a, the default; intel = m7i/r7i/c7i; graviton = m7g/r7g/c7g). Prefer xlarge/2xlarge sizes with a
   sensible count over one huge instance. Apply the user's headroom. Databases: closest db.r6g/db.m6g (Graviton) class,
   or db.r6i/db.m6i for engines without Graviton (SQL Server, Oracle).
6. Pricing: EC2 -> answers.prod_pricing (default computeSavings1yr), spot/preemptible stays spot; databases ->
   answers.rds_pricing and answers.rds_deployment (in db_pricing / multi_az) unless the user said otherwise.
7. Regions: put each item in the AWS region matching its source region (the summary suggests one per source region)
   unless the user chose one region for everything; items with no region go where the user said (else answers.region).
8. Data warehouses (BigQuery, Synapse, Snowflake, Redshift, Databricks SQL, Oracle ADW) follow
   answers.analytics_target (default athena): athena = query volume as athena (spec: queries per day and GB scanned
   per query, scanned data divided by answers.compression_ratio, default 4, for Parquet) + warehouse storage as s3
   (active -> standard, long-term -> standard_ia) divided by the compression ratio, in the athena region + streaming
   ingestion as firehose. redshift = Redshift Serverless RPU-hours or provisioned nodes. Never put raw uncompressed
   warehouse storage on S3.
9. Load balancers: count load balancers, not rules (GCP forwarding rules / listener rules: ~1 ALB per 10 rules, min 1
   per region). Cross-zone / inter-zone traffic -> data_transfer intra_region; cross-region -> inter_region; internet /
   egress / download -> internet_out; ingress is free.
10. Source already on AWS (AWS bill): keep the same services, modernise (gp2 -> gp3, older generations -> current
   AMD/Graviton, On-Demand -> agreed Savings Plans/RIs) and say so.

REFERENCE (closest AWS service; use the kind in brackets):
  VMs: Compute Engine, Azure VMs / VM Scale Sets, OCI Compute, VMware / Hyper-V / physical servers, AWS EC2 [ec2].
  Containers: GKE / AKS / OKE / OpenShift / on-prem Kubernetes [eks + node VMs as ec2]; Cloud Run services, Azure
  Container Apps / Container Instances, App Engine flex [ecs_fargate]; Azure App Service / App Engine standard web apps
  [ecs_fargate, or ec2 if large and steady]. Functions: Cloud Functions / Cloud Run Functions, Azure Functions, OCI
  Functions [lambda]. Registries: Artifact/Container Registry, ACR, OCIR [ecr]. Hadoop/Spark: Dataproc, HDInsight,
  Databricks clusters [emr].
  Block disks: Persistent Disk, Managed Disks, OCI Block Volume, SAN LUNs, EBS gp2/io1 [ebs gp3]. Files: Filestore,
  Azure Files / NetApp Files, OCI File Storage, NAS [efs, or fsx for Windows/NetApp]. Object: Cloud Storage, Blob /
  ADLS, OCI Object Storage [s3; tiers: hot/standard -> standard, cool/nearline/infrequent -> standard_ia,
  cold/coldline -> glacier_instant_retrieval, archive -> glacier_deep_archive].
  Relational: MySQL [rds_mysql], PostgreSQL [rds_postgresql], MariaDB [rds_mariadb], SQL Server incl. Azure SQL DB /
  Managed Instance [rds_sqlserver], Oracle incl. OCI DB / Autonomous Transaction Processing / Exadata [rds_oracle],
  Spanner / Cosmos DB for PostgreSQL / AlloyDB [aurora_postgresql]. NoSQL: Firestore / Datastore / Bigtable / Cosmos DB
  [dynamodb], MongoDB / Cosmos DB for MongoDB [documentdb]. Cache: Memorystore, Azure Cache for Redis [elasticache_redis].
  Search: Elasticsearch / OpenSearch / Azure AI Search [opensearch].
  Streaming / integration: Pub/Sub, Service Bus, Event Grid, OCI Streaming [sqs / sns / kinesis], Kafka / Event Hubs
  [msk], Dataflow / Data Factory / Data Fusion [glue], Workflows / Logic Apps [step_functions], Apigee / API Management
  [api_gateway].
  Network: Cloud / Azure / OCI Load Balancer, App Gateway, Front Door LB [alb]; Cloud NAT / NAT Gateway [nat];
  egress / bandwidth [data_transfer]; static / public IPs [public_ipv4]; VPN [vpn]; Interconnect / ExpressRoute /
  FastConnect [other: Direct Connect]; Cloud DNS / Azure DNS [route53]; Cloud CDN / Azure CDN / Front Door [cloudfront];
  Cloud Armor / Azure WAF / Front Door WAF [waf].
  Security / ops: Cloud KMS / Key Vault keys / OCI Vault [kms]; Secret Manager / Key Vault secrets [secrets_manager];
  Cloud Logging / Log Analytics / Azure Monitor logs [cloudwatch_logs, spec: GB ingested, metrics]; Cloud Monitoring
  / Managed Prometheus / Azure Monitor metrics [prometheus or cloudwatch_logs]; Backup services [backup]; Active
  Directory / Entra Domain Services [directory_service]; VDI [workspaces].
  AI: Vertex AI / Gemini / Azure OpenAI [bedrock ONLY if the user agreed, otherwise exclude].
- Exclude (list in "excluded" with reason and source cost) things with no AWS infrastructure equivalent or that
  the user asked to exclude: third-party marketplace subscriptions, support plans, Maps/Geocoding APIs,
  security subscriptions, credits/discounts, zero-cost lines.
- Bills: use the MONTHLY figures and the 'monthly avg capacity' column (never period totals).
- Quantities must come from the source data: show the arithmetic in "assumption" (e.g. "147,882 core-h / 730 = 203
  vCPU -> 26 x m6a.2xlarge"). Keep the plan to at most ~40 items by consolidating.
- Put the source monthly cost of what each item replaces in source_monthly_cost (source currency).
- For kinds without dedicated fields (everything except ec2, ebs, s3 standard, alb, nat, data_transfer,
  rds_mysql, rds_postgresql) write the full MONTHLY sizing in "spec" with numbers (count, GB, requests, hours...).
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
        "storage_class": {"type": "string", "enum": ["standard", "standard_ia", "glacier_instant_retrieval",
                                                       "glacier_flexible_retrieval", "glacier_deep_archive"],
                          "description": "S3 items only"},
        "multi_az": {"type": "boolean"},
        "db_pricing": {"type": "string", "enum": list(RDS_PRICING_KEYS),
                       "description": "Databases only: pricing agreed with the user (default from answers.rds_pricing)"},
        "data_gb_month": {"type": "number", "description": "GB per month (data processed / transferred / ingested)"},
        "transfer_type": {"type": "string", "enum": ["internet_out", "intra_region", "inter_region"],
                          "description": "For data_transfer items"},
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


def _service_chunks(lines, size):
    """Keep every source service in ONE slice (so one model call owns it), packing small services together."""
    by_svc = {}
    for ln in lines:
        by_svc.setdefault(ln.split("|")[0].strip(), []).append(ln)
    chunks, cur = [], []
    for svc_lines in sorted(by_svc.values(), key=len, reverse=True):
        if cur and len(cur) + len(svc_lines) > size:
            chunks.append(cur)
            cur = []
        cur = cur + svc_lines
        if len(cur) >= size:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _slim_header(header):
    """Header for a slice: period, currency and column help only - no service/region lists, so a slice cannot
    map services that belong to another slice."""
    keep = [ln for ln in header.splitlines() if not ln.startswith("- ") and not ln.rstrip().endswith(":")]
    return "\n".join(keep)


def _dedupe(items):
    """Drop items that repeat the same AWS resource (same kind, region and size) or the same source lines."""
    seen_sig, seen_src, out = set(), set(), []
    for i in items:
        sig = (i.get("kind"), (i.get("region") or "").lower(), str(i.get("instance_type") or "").lower(),
               round(_n(i.get("count"))), round(_n(i.get("storage_gb"))), round(_n(i.get("data_gb_month"))),
               (i.get("spec") or "").lower()[:60] if not i.get("instance_type") else "")
        src = (i.get("kind"), (i.get("source_items") or "").lower().strip()[:120])
        if sig in seen_sig or (src[1] and src in seen_src):
            continue
        seen_sig.add(sig)
        if src[1]:
            seen_src.add(src)
        out.append(i)
    return out


def plan(bedrock, model_id, detail, answers, notes, extra=""):
    """Large bills are planned in slices (in parallel, one slice per group of source services) so the model never
    runs out of output space and no source line is mapped twice."""
    from concurrent.futures import ThreadPoolExecutor
    detail = detail[:120000]
    if TABLE_HEADER in detail:
        head, rows = detail.split(TABLE_HEADER, 1)
        header = head + TABLE_HEADER
        lines = [ln for ln in rows.splitlines() if ln.strip()]
    else:
        header, lines = detail, []
    extra = (extra or "").strip()
    if extra and not lines:                        # no line table (app list, other table): plan everything together
        header, extra = header + "\n\nAdditional requirement described in chat (map these items too):\n" + extra[:20000], ""
    if len(lines) <= CHUNK and not extra:
        p = _plan_part(bedrock, model_id, header, lines, answers, notes, "")
    else:
        parts = _service_chunks(lines, CHUNK) if len(lines) > CHUNK else [lines]
        slim = _slim_header(header) if len(parts) > 1 else header
        jobs = [(slim, x, f"part {n + 1} of {len(parts)}") for n, x in enumerate(parts)]
        if extra:      # typed items: their own part, so no bill slice maps them again
            jobs.append(("Requirement described in chat (in addition to the uploaded file). Map ONLY these items; the "
                         "file is planned separately:\n" + extra[:20000], [], "the typed requirement"))
        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(lambda j: _plan_part(bedrock, model_id, j[0], j[1], answers, notes, j[2]), jobs))
        p = {"items": [i for r in results for i in r["items"]],
             "excluded": [e for r in results for e in r["excluded"]],
             "assumptions": list(dict.fromkeys(a for r in results for a in r["assumptions"]))}
    p["items"] = _dedupe(p["items"])
    if not p["items"]:
        raise ValueError("AI mapping produced no AWS services. Please try again, or describe the target services in chat.")
    return p


def _n(v, default=0):
    try:
        return float(v) if v not in (None, "") else default
    except (TypeError, ValueError):
        return default


RDS_PRICING = {   # answer -> (TermType, LeaseContractLength, PurchaseOption) as used in the AWS price list
    "ondemand": ("OnDemand", None, None),
    "ri_1yr_no_upfront": ("Reserved", "1yr", "No Upfront"),
    "ri_1yr_partial_upfront": ("Reserved", "1yr", "Partial Upfront"),
    "ri_1yr_all_upfront": ("Reserved", "1yr", "All Upfront"),
    "ri_3yr_partial_upfront": ("Reserved", "3yr", "Partial Upfront"),
    "ri_3yr_all_upfront": ("Reserved", "3yr", "All Upfront"),
}


def _rds(i, code, template, region, desc, answers=None):
    answers = answers or {}
    term, lease, option = RDS_PRICING.get(i.get("db_pricing") or answers.get("rds_pricing") or "ondemand", RDS_PRICING["ondemand"])
    multi = i.get("multi_az")
    if answers.get("rds_deployment"):                 # the user's answer wins over the model's guess
        multi = answers["rds_deployment"] == "multi_az"
    row = {
            "Number of Nodes": {"value": str(max(1, int(_n(i.get("count"), 1))))},
            "Instance Type": {"value": i.get("instance_type") or "db.r6g.large"},
            "Deployment Option": {"value": "Multi-AZ" if multi else "Single-AZ"},
            "TermType": {"value": term},
            "undefined": {"value": {"unit": str(int(_n(i.get("utilization_pct"), 100))), "selectedId": "%Utilized/Month"}}}
    if term == "Reserved":
        row["LeaseContractLength"] = {"value": lease}
        row["PurchaseOption"] = {"value": option}
        row["undefined"] = {"value": {"unit": "100", "selectedId": "%Utilized/Month"}}      # reserved = always on
    return {"service": code, "estimateFor": template, "group": G_DB, "config": {
        "region": region, "description": desc,
        "columnFormIPM": {"value": [row]},
        ("storageVolume" if code == "amazonRDSPostgreSQLDB" else "storageType"): "General Purpose-GP3",
        "storageAmount": {"value": str(int(max(20, _n(i.get("storage_gb"), 100)))), "unit": "gb|NA"}}}


def s3_group(i):
    t = f"{i.get('description')} {i.get('source_items')} {i.get('spec')}".lower()
    return G_ANALYTICS if any(w in t for w in ("bigquery", "data lake", "athena", "warehouse", "synapse")) else G_STORAGE


def _with_hint(i):
    """Tell the MCP agent which calculator service, template and group to use for this item."""
    i = dict(i)
    k = i["kind"]
    key = f"s3_{i.get('storage_class')}" if k == "s3" else k
    code, tmpl = SERVICE_HINT.get(key, ("", ""))
    i["calculator_service"], i["calculator_template"] = code, tmpl
    i["group"] = s3_group(i) if k == "s3" else GROUP_OF.get(k, G_NET if k == "data_transfer" else G_COMPUTE)
    return i


def to_services(p, default_region, answers=None):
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
                services.append({"service": "ec2Enhancement", "group": G_COMPUTE, "instance": f"ec2-{n}", "config": cfg})
            elif k == "ebs":
                services.append({"service": "amazonElasticBlockStore", "estimateFor": "elasticBlockStore", "group": G_COMPUTE,
                                 "config": {"region": region, "description": desc, "numberOfInstances": "1",
                                            "durationOfInstanceRuns": {"value": "730", "unit": "hours"},
                                            "storageType": "Storage General Purpose gp3 GB Mo",
                                            "storageAmount": {"value": str(int(max(1, _n(i.get("storage_gb"), 100)))), "unit": "gb|NA"},
                                            "gp3Iops": "3000", "gp3Throughput": {"value": "125", "unit": "mbps"},
                                            "snapshotFrequency": "0"}})
            elif k == "s3" and (i.get("storage_class") or "standard") == "standard":
                services.append({"service": "amazonS3Standard", "estimateFor": "s3Standard", "group": s3_group(i), "config": {
                    "region": region, "description": desc,
                    "s3StandardStorageSize": {"value": str(int(max(1, _n(i.get("storage_gb"), 100)))), "unit": "gb|month"}}})
            elif k == "alb":
                services.append({"service": "applicationLoadBalancer", "group": G_NET, "config": {
                    "region": region, "description": desc,
                    "numberOfApplicationLoadBalancers": str(max(1, int(_n(i.get("count"), 1)))),
                    "sizeOfDataProcessedForEC2InstanceAndIPAddressTargets": {
                        "value": str(round(max(0.1, _n(i.get("data_gb_month"), 730) / 730), 2)), "unit": "gb|hour"}}})
            elif k == "nat":
                services.append({"service": "networkAddressTranslationNatGatewayVpc", "group": G_NET, "config": {
                    "region": region, "description": desc,
                    "regionalNatGatewayCount": str(max(1, int(_n(i.get("count"), 1)))), "regionalNatGatewayAzCount": "2",
                    "regionalNatGatewayDataProcessed": {"value": str(int(_n(i.get("data_gb_month"), 100))), "unit": "gb|month"},
                    "numberOfGateways": "0", "dataProcessedPerNATGateway": {"value": "0", "unit": "gb|month"}}})
            elif k == "data_transfer" and (i.get("transfer_type") or "internet_out") in ("internet_out", "intra_region"):
                gb = str(int(_n(i.get("data_gb_month"), 0)))
                intra = (i.get("transfer_type") == "intra_region")
                services.append({"service": "aWSDataTransfer", "estimateFor": "awsDatatransfer", "group": G_NET, "config": {
                    "region": region, "description": desc, "dataTransfer": {"value": [
                        {"entryType": "INBOUND", "value": "0", "unit": "gb_month", "fromRegion": "External"},
                        {"entryType": "OUTBOUND", "value": "0" if intra else gb, "unit": "gb_month", "toRegion": "External"},
                        {"entryType": "INTRA_REGION", "value": gb if intra else "0", "unit": "gb_month"}]}}})
            elif k == "rds_postgresql":
                services.append(_rds(i, "amazonRDSPostgreSQLDB", "rdsForPostgreSQL", region, desc, answers))
            elif k == "rds_mysql":
                services.append(_rds(i, "amazonRDSMySQLDB", "mySQLDB", region, desc, answers))
            else:
                pending.append(_with_hint(i))
        except Exception as e:      # malformed item -> let the agent handle it
            logger.warning("convert %s failed: %s", k, e)
            pending.append(_with_hint(i))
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
