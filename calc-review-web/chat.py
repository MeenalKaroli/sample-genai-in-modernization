"""Chat front end: the model reads the uploaded inventory summary, asks the questions it needs in plain
language, confirms, then calls start_estimate (or review_link for an existing calculator link)."""
import json
import logging
import re
from collections import Counter

import sizing

logger = logging.getLogger()

_CACHE = {}   # upload key -> summary text (warm Lambda reuse)

SYSTEM = """You are the Redington AWS migration estimate assistant, chatting with a pre-sales or solutions colleague.
Your job: turn whatever inventory they upload into an AWS Pricing Calculator estimate, then a review report.
Files can be: an RVTools export or server list, a cloud bill or cost/usage export (GCP, Azure, AWS or other), or any
other table (application list, database list, storage report...). The uploaded inventory summary below says which.

How to work:
1. The user can EITHER describe the requirement in the chat (e.g. "40 Linux VMs 8 vCPU/32 GB, 2 MySQL DBs 500 GB,
   10 TB S3, Mumbai, 3-year savings plan") OR upload a file with the paperclip (RVTools, server list, GCP/Azure/AWS bill,
   usage report or any Excel/CSV) OR both. Never insist on a file. If they paste an AWS Pricing Calculator link, call review_link.
   If they only greet, briefly offer both options.
2. When a file is uploaded, give a short summary (3-5 lines) of what you found, in plain language.
   When the requirement is typed, restate it as a short structured list (compute, databases, storage, network, other)
   and ask for any missing basics: quantities, vCPU/RAM or instance size, OS, storage GB, database engine/size/HA,
   environment (prod/non-prod), hours (24x7 or office hours). Fill gaps with sensible stated defaults.
3. Ask only the questions that matter for THIS file, max 2-3 per message, each with a suggested default so they can say "ok".
   For a SERVER INVENTORY ask about: target region (default Mumbai ap-south-1); match specs or right-size from utilisation
   (only if utilisation data exists; default headroom 30%); prod pricing (default Compute Savings Plan 1yr) and non-prod
   pricing/hours (default On-Demand, office hours); SQL Server licence only if SQL servers were detected; RHEL/SUSE licence
   only if present; powered-off servers only if any; storage used vs provisioned; optional extras; estimate name.
   For a TYPED REQUIREMENT ask the same commercial questions (region, pricing model / Savings Plans, Graviton, HA,
   prod vs non-prod hours, extras like load balancers, NAT, backup, data transfer, estimate name).
   For a CLOUD BILL, FIRST confirm the BILLING PERIOD shown in the summary (e.g. "This bill covers about 3 months
   (1 Sep to 2 Dec), so I'll size from monthly averages, correct?"). If it says unknown, ask how many months it covers.
   This matters because every size is calculated from it. Then show the cost split by source region and ask which AWS
   region each should map to (default: Mumbai -> ap-south-1, Americas/US -> us-east-1) and where the services with no
   region in the bill (global services such as a data warehouse, functions, DNS or CDN) should go.
   For an APPLICATION / DATABASE LIST or any table WITHOUT sizes (no vCPU, RAM, GB or usage), propose a standard size
   per tier and environment (e.g. prod web = 2 x m6a.large behind an ALB, prod DB = db.r6g.large Multi-AZ with the
   listed GB, non-prod = half size, office hours), show it as a short table and ask the user to confirm or correct.
   Put the agreed sizes in "requirements" so the estimate uses them.
   For a CLOUD BILL / USAGE REPORT / OTHER TABLE also ask about: target AWS region (default: same geography as the source,
   e.g. Mumbai ap-south-1 for asia-south1/Mumbai); like-for-like vs right-sized (e.g. 20% headroom or 10-20% lower);
   commitments (map committed-use/reserved to Savings Plans 1yr/3yr? default Compute Savings Plan 3yr for committed
   workloads, On-Demand for the rest; keep spot/preemptible as Spot?); EC2 family (AMD default, Intel or Graviton);
   managed databases HA (Multi-AZ when the source is regional/HA); AI/ML usage like Vertex AI, Gemini or Azure OpenAI ->
   Amazon Bedrock equivalent or exclude (default exclude, mention it separately); third-party marketplace, support,
   Maps/Geocoding APIs and security subscriptions (default exclude); workloads in other regions (e.g. US) keep in a
   matching AWS region?; estimate name. Mention the biggest cost areas so the user knows what drives the estimate.
   DATABASES: whenever the file or the typed requirement has databases (Cloud SQL, Azure SQL / Database for MySQL /
   PostgreSQL, RDS, SQL Server or Oracle servers, MySQL/PostgreSQL VMs to move to managed RDS...), ALWAYS ask before
   creating the estimate, in one question:
   (a) database pricing: On-Demand, or Reserved Instances 1 year (No / Partial / All Upfront) or 3 years (Partial / All
       Upfront) - suggest Reserved 1 year No Upfront for production, because MAP needs optimized pricing (not-optimized
       ARR under 10%); (b) Single-AZ or Multi-AZ (suggest Multi-AZ for production, or match the source: zonal = Single-AZ,
       regional/HA = Multi-AZ); (c) the engine if it is not clear. Put the answers in rds_pricing and rds_deployment.
   If the source has a data warehouse (BigQuery, Synapse, Snowflake), ask in one question: Athena serverless + S3 data
   lake (suggested) or Redshift; and the compression assumption when moving to Parquet (suggest 4:1). Put them in
   analytics_target and compression_ratio. Also confirm the EC2 family: AMD (m6a/r6a/c6a, suggested, cheaper),
   Intel (m7i/r7i/c7i) or Graviton (m7g/r7g/c7g) - put it in instance_family.
4. Keep it to about 3-4 short rounds. If the user says "use defaults" or similar, accept defaults for everything not yet answered.
5. Before starting, show a short bullet summary of all choices and ask "Shall I create the estimate?". When they confirm,
   call start_estimate with all answers (for bills include source_period_months; with databases include rds_pricing
   and rds_deployment), and put every other agreed
   assumption in "notes" in full, including the region mapping. If the requirement
   was typed (with or without a file), put the COMPLETE agreed requirement list with all quantities and sizes in
   "requirements".
6. If an estimate failed (a message starting "Sorry, that failed"), do NOT guess causes or invent AWS services or
   options. Say briefly that it failed, quote the error in one line, and offer to retry with the same choices (or ask if
   they want to change something specific). Only real AWS services exist; never suggest services that do not exist.
7. Never invent prices or instance sizes yourself in chat; the estimate job does the mapping, sizing and pricing.
Be concise, warm and professional. Use simple English."""

ANSWER_PROPS = {
    "estimate_name": {"type": "string"},
    "region": {"type": "string", "description": "AWS region code, e.g. ap-south-1"},
    "sizing": {"type": "string", "enum": ["match", "rightsize"]},
    "headroom_pct": {"type": "number"},
    "storage_basis": {"type": "string", "enum": ["used", "provisioned"]},
    "storage_headroom_pct": {"type": "number"},
    "prod_pricing": {"type": "string", "enum": ["ondemand", "computeSavings1yr", "computeSavings3yr",
                                                "instanceSavings1yr", "instanceSavings3yr"]},
    "nonprod_pricing": {"type": "string", "enum": ["ondemand", "computeSavings1yr"]},
    "nonprod_hours": {"type": "string", "enum": ["office", "always"]},
    "sql_licence": {"type": "string", "enum": ["byol", "detected", "standard", "enterprise", "web"]},
    "rhel_licence": {"type": "string", "enum": ["byol", "included"]},
    "suse_licence": {"type": "string", "enum": ["byol", "included"]},
    "include_powered_off": {"type": "boolean"},
    "burstable_nonprod": {"type": "boolean"},
    "generation": {"type": "string", "enum": ["7i", "6i"]},
    "alb_count": {"type": "number"},
    "nat_count": {"type": "number"},
    "backup_s3_gb": {"type": "number"},
    "data_transfer_out_gb": {"type": "number"},
    "requirements": {"type": "string", "description": "The full typed workload requirement agreed in the chat, item by "
                     "item with quantities and sizes (servers, databases, storage, network, other services). Empty if "
                     "everything comes from the uploaded file."},
    "rds_pricing": {"type": "string", "enum": ["ondemand", "ri_1yr_no_upfront", "ri_1yr_partial_upfront",
                    "ri_1yr_all_upfront", "ri_3yr_partial_upfront", "ri_3yr_all_upfront"],
                    "description": "Pricing for managed databases (RDS/Aurora), as agreed with the user"},
    "rds_deployment": {"type": "string", "enum": ["single_az", "multi_az"],
                       "description": "Database deployment, as agreed with the user"},
    "analytics_target": {"type": "string", "enum": ["athena", "redshift"],
                         "description": "Target for BigQuery / data warehouse workloads"},
    "compression_ratio": {"type": "number", "description": "Raw-to-Parquet compression assumed for the data lake, e.g. 4"},
    "instance_family": {"type": "string", "enum": ["amd", "intel", "graviton"]},
    "source_period_months": {"type": "number", "description": "For bills: how many months of usage the file covers, "
                             "as confirmed by the user (the summary shows the detected BILLING PERIOD)."},
    "notes": {"type": "string", "description": "All other assumptions agreed in the chat, in full: service mappings "
              "(e.g. Gemini -> Bedrock or exclude), exclusions, HA choices, Graviton yes/no, growth/headroom, spot usage, "
              "commitment choices, regions for non-India workloads."},
}

TOOLS = [
    {"toolSpec": {"name": "start_estimate",
                  "description": "Create the AWS Pricing Calculator estimate from the uploaded inventory and review it. "
                                 "Call only after the user confirmed the choices.",
                  "inputSchema": {"json": {"type": "object", "properties": ANSWER_PROPS, "required": ["region"]}}}},
    {"toolSpec": {"name": "review_link",
                  "description": "Review an existing AWS Pricing Calculator share link the user pasted.",
                  "inputSchema": {"json": {"type": "object",
                                           "properties": {"calculator_url": {"type": "string"}},
                                           "required": ["calculator_url"]}}}},
]


def inventory_summary(kind, servers, filename):
    a = sizing.merge_answers({})
    total = len(servers)
    templates = sum(1 for s in servers if s["template"])
    off = sum(1 for s in servers if not s["template"] and not s["powered_on"])
    live = [s for s in servers if not s["template"] and s["powered_on"]]
    fam = Counter(sizing.os_family(s.get("os_text")) if s.get("os_text") else s["os"] for s in live)
    sql = [s for s in live if sizing.os_family(s.get("os_text") or s["os"]) == "windows" and
           sizing.SQL_PATTERN.search(f"{s['name']} {s.get('os_text', '')} {s.get('notes', '')}")]
    editions = Counter(sizing.sql_edition(f"{s.get('notes', '')} {s.get('os_text', '')}") or "unknown" for s in sql)
    util = sum(1 for s in live if s.get("cpu_util") is not None or s.get("mem_util") is not None)
    prod = sum(1 for s in live if s["env"] == "prod")
    lines = [
        f"File: {filename} ({kind})",
        f"Servers in file: {total}; powered on: {len(live)}; powered off: {off}; templates: {templates}",
        f"Production: {prod}; non-production: {len(live) - prod} (detected from names/environment column)",
        f"OS mix (powered on): " + ", ".join(f"{k}: {v}" for k, v in fam.most_common()),
        f"SQL Server servers detected: {len(sql)}" + (f" (editions: {dict(editions)}; e.g. {', '.join(s['name'] for s in sql[:5])})" if sql else ""),
        f"Servers with utilisation data: {util} of {len(live)}",
        f"Total vCPU {sum(s['vcpu'] for s in live)}, RAM {round(sum(s['mem_gib'] for s in live))} GB, "
        f"used storage {round(sum(s['storage_gib_used'] for s in live))} GB, provisioned {round(sum(s['storage_gib_provisioned'] for s in live))} GB",
    ]
    return "\n".join(lines)


def _messages(history):
    out = []
    for m in history[-40:]:
        role = "assistant" if m.get("role") == "assistant" else "user"
        text = str(m.get("text") or "").strip()[:6000]
        if not text:
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"][0]["text"] += "\n" + text
        else:
            out.append({"role": role, "content": [{"text": text}]})
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out or [{"role": "user", "content": [{"text": "Hi"}]}]


def chat_turn(bedrock, model_id, history, summary):
    """Returns {"reply": str, "action": None | ("estimate", answers) | ("review", url)}."""
    system = SYSTEM + ("\n\nUploaded inventory summary (computed by code):\n" + summary if summary
                       else "\n\nNo file uploaded. The user may describe the requirement in chat instead.")
    r = bedrock.converse(modelId=model_id, system=[{"text": system}], messages=_messages(history),
                         toolConfig={"tools": TOOLS}, inferenceConfig={"maxTokens": 1500, "temperature": 0.3})
    content = r["output"]["message"]["content"]
    text = "\n".join(b["text"] for b in content if "text" in b).strip()
    text = re.sub(r"<thinking>[\s\S]*?</thinking>", "", text).strip()
    for b in content:
        tu = b.get("toolUse")
        if not tu:
            continue
        inp = tu.get("input") or {}
        if isinstance(inp, str):
            try:
                inp = json.loads(inp)
            except ValueError:
                inp = {}
        if tu["name"] == "start_estimate":
            return {"reply": text or "Great, creating the estimate now. This takes a few minutes.",
                    "action": ("estimate", {k: v for k, v in inp.items() if k in ANSWER_PROPS})}
        if tu["name"] == "review_link":
            return {"reply": text or "Reviewing that calculator link now.",
                    "action": ("review", str(inp.get("calculator_url") or ""))}
    return {"reply": text or "Sorry, could you say that again?", "action": None}
