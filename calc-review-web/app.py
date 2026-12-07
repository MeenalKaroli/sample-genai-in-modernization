"""Calculator Review web app (Lambda behind API Gateway HTTP API + Cognito JWT).

Routes:
  GET  /             -> login + review page (public HTML, no secrets)
  POST /review       -> start a review job (JWT required), returns {"job": id}
  GET  /review/{id}  -> job status / report (JWT required)
The heavy work runs in an async self-invocation (event {"worker": true, ...}).
"""
import base64
import ast
import json
import logging
import os
import time
import uuid
from pathlib import Path

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from calculator_review_agent.core.analyzer import CalcReviewAnalyzer
import sizing
import ai_sizing
import chat
import sessions
import digest
import mapper
import calc_estimator

logger = logging.getLogger()
logger.setLevel(logging.INFO)

HERE = Path(__file__).parent
BUCKET = os.environ["JOBS_BUCKET"]
MODEL_ID = os.environ.get("MODEL_ID", "global.amazon.nova-2-lite-v1:0")
FALLBACK_MODEL_ID = os.environ.get("FALLBACK_MODEL_ID", "global.amazon.nova-2-lite-v1:0")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "10000"))

s3 = boto3.client("s3", config=Config(signature_version="s3v4"),
                  endpoint_url=f"https://s3.{os.environ.get('AWS_REGION', 'us-east-1')}.amazonaws.com")
lam = boto3.client("lambda")
_bedrock_raw = boto3.client("bedrock-runtime", region_name="us-east-1",
                            config=Config(retries={"max_attempts": 8, "mode": "adaptive"},
                                          connect_timeout=10, read_timeout=300))


class _BedrockWithFallback:
    """If the chosen model is blocked (e.g. SCP denies Anthropic) or unavailable, use the fallback model instead
    of failing. Remembers the switch for the rest of this Lambda container."""
    blocked = set()

    def converse(self, **kw):
        mid = kw.get("modelId")
        if mid in self.blocked and FALLBACK_MODEL_ID:
            kw["modelId"] = FALLBACK_MODEL_ID
        try:
            return _bedrock_raw.converse(**kw)
        except ClientError as e:
            code = e.response.get("Error", {}).get("Code", "")
            msg = str(e).lower()
            model_problem = code in ("AccessDeniedException", "ResourceNotFoundException") or (
                code == "ValidationException" and ("model" in msg or "inference profile" in msg))
            if not model_problem or not FALLBACK_MODEL_ID or kw.get("modelId") == FALLBACK_MODEL_ID:
                raise
            logger.warning("Model %s unavailable (%s: %s); using fallback %s", kw.get("modelId"), code,
                           str(e)[:200], FALLBACK_MODEL_ID)
            self.blocked.add(mid)
            kw["modelId"] = FALLBACK_MODEL_ID
            return _bedrock_raw.converse(**kw)

    def __getattr__(self, name):
        return getattr(_bedrock_raw, name)


bedrock = _BedrockWithFallback()

PROMPT = (HERE / "calculator_review_agent" / "prompts" / "system_prompt.md").read_text()
HTML = (HERE / "index.html").read_text()

TOOL = {
    "toolSpec": {
        "name": "analyze_calculator_url",
        "description": (
            "Fetch and analyze an AWS Pricing Calculator URL (ESC or non-ESC). Returns per-service costs, "
            "MAP-qualified MRR, data transfer exclusions, Savings Plan / RI / EBS / Graviton optimizations, "
            "modernization pathways and validation."
        ),
        "inputSchema": {
            "json": {
                "type": "object",
                "properties": {"calculator_url": {"type": "string", "description": "AWS Pricing Calculator share link"}},
                "required": ["calculator_url"],
            }
        },
    }
}


def _resp(code, body, ctype="application/json"):
    return {
        "statusCode": code,
        "headers": {"Content-Type": ctype, "Cache-Control": "no-store"},
        "body": body if isinstance(body, str) else json.dumps(body),
    }


def _put_job(job, data):
    s3.put_object(
        Bucket=BUCKET,
        Key=f"jobs/{job}.json",
        Body=json.dumps(data).encode(),
        ContentType="application/json",
    )


UNPRICED_MSG = """### Review is waiting for prices

This calculator estimate was saved by the tool, so it does not contain prices yet (the AWS calculator works out prices
in the browser). Reviewing it now would show **$0 for every service** and wrongly say that nothing is MAP eligible.

**To get the review (one minute):**
1. Open the calculator link above.
2. Wait for the prices to appear. If you see an **Update estimate** button, click it.
3. Click **Share**, then **Agree and continue**, then **Copy public link**.
4. Paste that new link in the chat (for example: "review this link ..."). The full review and MAP check will run on it.
"""


def _is_unpriced(url):
    """True when the saved estimate has services but no costs (typical for MCP-built estimates)."""
    try:
        raw = CalcReviewAnalyzer().analyze_url(url).get("raw_services") or []
    except Exception:
        return False
    return bool(raw) and not any(float(r.get("monthly_cost") or 0) for r in raw)


EXC_REASON = {
    "data_transfer": "Data transfer is excluded from MAP funding",
    "glacier_deep_archive": "S3 Glacier Deep Archive is excluded from MAP funding",
    "support": "AWS Support plans are excluded from MAP funding",
}


def _map_funding_section(url, analysis=None):
    """Deterministic MAP eligibility split, read from the analyzer (same numbers as the review)."""
    try:
        raw = (analysis or CalcReviewAnalyzer().analyze_url(url)).get("raw_services") or []
    except Exception as e:
        logger.warning("map funding section failed: %s", e)
        return ""
    if not raw or not any(float(r.get("monthly_cost") or 0) for r in raw):
        return ""
    esc = lambda x: str(x or "").replace("|", "/").replace("\n", " ")
    elig, inel = [], []
    for r in raw:
        m = float(r.get("monthly_cost") or 0)
        exc = float(r.get("monthly_always_excluded") or 0)
        q = float(r.get("map_qualified_mrr") if r.get("map_qualified_mrr") is not None else m - exc)
        name = esc(r.get("description") or r.get("service_name"))[:70]
        svc = esc(r.get("service_name") or r.get("service_code"))[:45]
        reg = esc(r.get("region"))
        if exc > 0.005:
            t = "other"
            try:
                t = ast.literal_eval(r.get("exclusion_breakdown") or "{}").get("type") or "other"
            except Exception:
                pass
            reason = EXC_REASON.get(t, "Not MAP eligible")
            if q > 0.005:
                reason += f" (only the excluded part; {q:,.2f}/month of this line is eligible)"
            inel.append((exc, svc, name, reg, reason))
        if q > 0.005:
            elig.append((q, svc, name, reg))
    tot_m = sum(float(r.get("monthly_cost") or 0) for r in raw)
    tot_q = sum(x[0] for x in elig)
    tot_x = sum(x[0] for x in inel)
    out = ["", "", "---", "", "## MAP funding eligibility (calculated from the estimate)", "",
           f"| | Monthly (USD) | Annual (USD) | Share |", "|---|---:|---:|---:|",
           f"| Total estimate | {tot_m:,.2f} | {tot_m * 12:,.2f} | 100% |",
           f"| **MAP eligible** | {tot_q:,.2f} | **{tot_q * 12:,.2f}** | {tot_q / tot_m:.1%} |",
           f"| **Not eligible for MAP funding** | {tot_x:,.2f} | **{tot_x * 12:,.2f}** | {tot_x / tot_m:.1%} |", ""]
    out += ["### Not eligible for MAP funding", ""]
    if inel:
        out += ["| Service | Line | Region | Excluded monthly | Excluded annual | Reason |", "|---|---|---|---:|---:|---|"]
        out += [f"| {svc} | {n} | {reg} | {x:,.2f} | {x * 12:,.2f} | {why} |"
                for x, svc, n, reg, why in sorted(inel, reverse=True)]
    else:
        out.append("No excluded services found in this estimate.")
    out += ["", "_Also outside MAP funding, even when not shown in the calculator: AWS Marketplace purchases, AWS "
            "Support, credits and taxes. Confirm the final eligible ARR with your AWS partner manager._", "",
            f"### MAP eligible services ({len(elig)})", "",
            "| Service | Line | Region | Eligible monthly | Eligible annual (ARR) |", "|---|---|---|---:|---:|"]
    out += [f"| {svc} | {n} | {reg} | {q:,.2f} | {q * 12:,.2f} |" for q, svc, n, reg in sorted(elig, reverse=True)]
    return "\n".join(out)


def run_review(url):
    """Agent loop: model decides to call the analyzer tool, then writes the 3-tab report."""
    if _is_unpriced(url):
        return UNPRICED_MSG
    messages = [{"role": "user", "content": [{"text": f"Review this AWS Pricing Calculator estimate: {url}"}]}]
    for _ in range(6):
        r = bedrock.converse(
            modelId=MODEL_ID,
            system=[{"text": PROMPT}],
            messages=messages,
            toolConfig={"tools": [TOOL]},
            inferenceConfig={"maxTokens": MAX_TOKENS, "temperature": 0.2},
        )
        msg = r["output"]["message"]
        messages.append(msg)
        if r.get("stopReason") == "tool_use":
            results = []
            for block in msg["content"]:
                tu = block.get("toolUse")
                if not tu:
                    continue
                target = (tu.get("input") or {}).get("calculator_url") or url
                try:
                    out = CalcReviewAnalyzer().analyze_url(target)
                    results.append({"toolResult": {"toolUseId": tu["toolUseId"],
                                                   "content": [{"text": json.dumps(out, default=str)}]}})
                except Exception as e:  # report tool errors back to the model
                    logger.exception("analyzer failed")
                    results.append({"toolResult": {"toolUseId": tu["toolUseId"],
                                                   "content": [{"text": f"Error: {e}"}], "status": "error"}})
            messages.append({"role": "user", "content": results})
            continue
        text = "\n".join(b["text"] for b in msg["content"] if "text" in b).strip()
        if r.get("stopReason") == "max_tokens":
            text += "\n\n_(Report truncated: model output limit reached.)_"
        return (text or "_The model returned an empty response. Please try again._") + _map_funding_section(url)
    return "_Stopped: the model made too many tool calls._"


def _estimate_worker(event):
    job = event["job"]
    started = event.get("started", int(time.time()))
    answers = event.get("answers") or {}
    key = event.get("key") or ""
    req = str(answers.get("requirements") or "").strip()
    if not key:                                   # typed requirement only -> AI mapping path
        if not req:
            raise ValueError("No inventory file and no requirement description to estimate from.")
        d = {"kind": "prompt", "currency": "",
             "summary": "Source: requirement described in chat.",
             "detail": "Source: requirement described in chat (no file). Quantities below are the agreed target "
                       "requirement; size AWS services directly from them.\n\n" + req[:20000]}
        return _generic_worker(job, started, answers, d, event)
    filename = key.rsplit("/", 1)[-1]
    _put_job(job, {"status": "running", "stage": "Reading inventory", "started": started})
    data = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    try:
        months_override = float(answers.get("source_period_months") or 0) or None
    except (TypeError, ValueError):
        months_override = None
    d = digest.build_digest(data, filename, months_override)
    if req and d["kind"] == "server_inventory":
        answers = {**answers, "notes": (str(answers.get("notes") or "") + "\nAdditional typed requirement: " + req)[:4000]}
    if d["kind"] != "server_inventory" or req:
        if d["kind"] == "server_inventory":      # file + extra typed items: map everything together
            kind, servers = sizing.parse_inventory(data, filename)
            d = {"kind": "server_inventory+prompt", "currency": "",
                 "summary": f"Source: server inventory ({filename}) plus requirement described in chat.",
                 "detail": chat.inventory_summary(kind, servers, filename) + "\n\nServers (name | env | OS | vCPU | RAM GB | "
                           "used GB | CPU% | Mem%):\n" + "\n".join(
                               f"{x['name'][:40]} | {x['env']} | {(x.get('os_text') or x['os'])[:30]} | {x['vcpu']} | "
                               f"{round(x['mem_gib'])} | {round(x['storage_gib_used'])} | "
                               f"{'-' if x.get('cpu_util') is None else round(x['cpu_util'] * 100)} | "
                               f"{'-' if x.get('mem_util') is None else round(x['mem_util'] * 100)}"
                               for x in servers if not x['template'] and (x['powered_on'] or answers.get('include_powered_off')))[:40000]
                           + "\n\nAdditional requirement described in chat:\n" + req}
        else:
            d = {**d, "extra_req": req}          # planned as its own part, never mixed into the bill lines
        return _generic_worker(job, started, answers, d, event)
    kind, servers = sizing.parse_inventory(data, filename)
    a = sizing.merge_answers(answers)
    elig, skipped = sizing.eligible_servers(servers, a)
    if not elig:
        raise ValueError(f"No servers to size ({len(servers)} found, {skipped} skipped as templates/powered off). "
                         "Tick 'Include powered-off servers' or check the file.")
    picks, ai_log = {}, []
    if a["engine"] == "ai":
        _put_job(job, {"status": "running", "stage": f"AI is sizing {len(elig)} servers", "started": started})
        catalog = sizing.instance_catalog(a["generation"], a["burstable_nonprod"])
        picks, ai_log = ai_sizing.ai_size(bedrock, MODEL_ID, elig, a, catalog)
    rows, skipped, a = sizing.size_servers(servers, answers, picks)
    groups = sizing.group_rows(rows)
    table = sizing.sizing_markdown(groups, rows, skipped, kind, a)
    _put_job(job, {"status": "running", "stage": f"Creating calculator estimate ({len(rows)} servers, {len(groups)} groups)",
                   "started": started, "sizing": table})
    alt_gen = "6i" if a["generation"] != "6i" else "5"
    attempts = [("full", sizing.build_services(groups, a)),
                (f"{alt_gen} instances", sizing.build_services(groups, a, generation_override=alt_gen)),
                ("EC2 only", sizing.build_services(groups, a, generation_override=alt_gen, include_extras=False))]
    est = calc_estimator.create_estimate(attempts, a["estimate_name"][:80] or "Migration estimate", bedrock, MODEL_ID)
    if not est.get("url"):
        raise ValueError("Could not create the calculator estimate: " + (est.get("error") or "unknown error"))
    url = est["url"]
    if est.get("dropped"):
        table += "\n\n**Could not be added to the calculator (add manually):** " + ", ".join(map(str, est["dropped"]))
    _put_job(job, {"status": "running", "stage": "Reviewing the new estimate", "started": started,
                   "sizing": table, "calculator_url": url})
    report = run_review(url)
    _put_job(job, {"status": "done", "url": url, "calculator_url": url, "sizing": table, "build_log": ai_log + (est.get("log") or []),
                   "user": event.get("user"), "model": MODEL_ID, "started": started,
                   "finished": int(time.time()), "report": report})


def _plan_vs_calculator(url, services, pending):
    """Read the saved calculator back and compare it with what we intended to put in it."""
    try:
        out = CalcReviewAnalyzer().analyze_url(url)
    except Exception as e:
        return f"\n\n_Plan vs calculator check skipped: {str(e)[:150]}_"
    raw = out.get("raw_services") or []
    if not raw:
        return "\n\n_Plan vs calculator check: could not read the saved estimate._"
    esc = lambda t: str(t or "").replace("|", "/").replace("\n", " ")
    found = " ".join(f"{r.get('description', '')} {r.get('service_name', '')}".lower() for r in raw)
    intended = [(x.get("config") or {}).get("description") or x.get("service") for x in services] + \
               [p.get("description") or p.get("kind") for p in pending]
    missing = list(dict.fromkeys(d for d in intended if d and d.lower()[:40] not in found))
    total = sum(float(r.get("monthly_cost") or 0) for r in raw)
    cost_txt = f"USD {total:,.2f}/month" if total else "prices not saved yet (open the link to see them)"
    lines = ["", "", "### Plan vs calculator (read back from the saved estimate)", "",
             f"**{len(raw)} line items in the calculator, {cost_txt}.** "
             + ("✅ Every planned item is present." if not missing else
                f"⚠️ {len(missing)} planned item(s) not found in the calculator: " + "; ".join(map(esc, missing[:15]))),
             "", "| Service | Region | Description | Configuration | USD / month |", "|---|---|---|---|---|"]
    for r in sorted(raw, key=lambda r: -float(r.get("monthly_cost") or 0))[:60]:
        lines.append(f"| {esc(r.get('service_name'))} | {esc(r.get('region'))} | {esc(r.get('description'))[:60]} | "
                     f"{esc(r.get('config_summary'))[:140]} | "
                     + (f"{float(r.get('monthly_cost') or 0):,.2f} |" if total else "- |"))
    return "\n".join(lines)


def _generic_worker(job, started, answers, d, event):
    """Cloud bill / usage report / any table: AI maps to AWS, MCP builds the estimate, then review."""
    a = sizing.merge_answers(answers)
    notes = str(answers.get("notes") or "")[:4000]
    answers = {k: v for k, v in answers.items() if k != "requirements"}
    _put_job(job, {"status": "running", "stage": "AI is mapping the inventory to AWS services", "started": started})
    p = mapper.plan(bedrock, MODEL_ID, d["detail"], {k: v for k, v in answers.items() if k != "notes"}, notes,
                    extra=d.get("extra_req") or "")
    services, pending = mapper.to_services(p, a["region"], answers)
    table = mapper.mapping_markdown(p, d["summary"], d.get("currency"))
    _put_job(job, {"status": "running", "started": started, "sizing": table,
                   "stage": f"Creating calculator estimate ({len(services)} core + {len(pending)} other services)"})
    est = calc_estimator.create_estimate_generic(services, pending, a["estimate_name"][:80] or "Migration estimate",
                                                 bedrock, MODEL_ID)
    if not est.get("url"):
        raise ValueError("Could not create the calculator estimate: " + (est.get("error") or "unknown error"))
    if est.get("dropped"):
        table += "\n\n**Could not be added to the calculator (add manually):** " + ", ".join(map(str, est["dropped"]))
    for note in [l for l in (est.get("log") or []) if str(l).startswith("NOTE:")]:
        table += "\n\n**" + note[5:].strip() + "**"
    if pending and not est.get("added_pending"):
        names = ", ".join(map(str, est.get("not_added") or [f"{i.get('kind')} ({i.get('description')})" for i in pending]))
        table += f"\n\n**Not added to the calculator automatically (add manually):** {names}"
    url = est["url"]
    _put_job(job, {"status": "running", "stage": "Checking the calculator against the plan", "started": started,
                   "sizing": table, "calculator_url": url})
    table += _plan_vs_calculator(url, services, pending)
    _put_job(job, {"status": "running", "stage": "Reviewing the new estimate", "started": started,
                   "sizing": table, "calculator_url": url})
    report = run_review(url)
    _put_job(job, {"status": "done", "url": url, "calculator_url": url, "sizing": table, "build_log": est.get("log"),
                   "user": event.get("user"), "model": MODEL_ID, "started": started,
                   "finished": int(time.time()), "report": report})


class _Ctx:
    function_name = os.environ.get("AWS_LAMBDA_FUNCTION_NAME", "calc-review-web-v2")


def _chat_worker(event):
    job, key, history = event["job"], event.get("key") or "", event.get("messages") or []
    claims = {"email": event.get("user")}
    try:
        summary = _summary_for(key) if key else None
        out = chat.chat_turn(bedrock, MODEL_ID, history, summary)
        resp = {"status": "done", "kind": "chat", "reply": out["reply"]}
        act = out["action"]
        if act and act[0] == "estimate":
            if not key and not str(act[1].get("requirements") or "").strip():
                resp["reply"] = ("Please describe the workloads (servers, databases, storage, other services) or upload "
                                 "an inventory file with the paperclip, then I can create the estimate.")
            else:
                resp["job"] = _start_estimate_job(_Ctx, key, {**act[1], "engine": "ai"}, claims)
                resp["answers"] = act[1]
        elif act and act[0] == "review":
            url = act[1].strip()
            if url.startswith("https://") and "id=" in url:
                resp["job"] = _start_review_job(_Ctx, url, claims)
            else:
                resp["reply"] = "That doesn't look like a calculator share link. It should contain ?id=..."
        _put_job(job, resp)
    except Exception as e:
        logger.exception("chat failed")
        _put_job(job, {"status": "error", "kind": "chat", "error": f"The assistant could not reply ({str(e)[:300]}). Please send your message again."})


def _worker(event):
    job = event["job"]
    started = event.get("started", int(time.time()))
    if event.get("kind") == "chat":
        _chat_worker(event)
        return
    if event.get("kind") == "estimate":
        try:
            _estimate_worker(event)
        except Exception as e:
            logger.exception("estimate failed")
            _put_job(job, {"status": "error", "started": started, "error": str(e)[:3000]})
        return
    try:
        report = run_review(event["url"])
        _put_job(job, {"status": "done", "url": event["url"], "user": event.get("user"), "model": MODEL_ID,
                       "started": started, "finished": int(time.time()), "report": report})
    except Exception as e:
        logger.exception("review failed")
        _put_job(job, {"status": "error", "url": event["url"], "started": started, "error": str(e)[:2000]})


def _json_body(event):
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode()
    try:
        return json.loads(raw)
    except ValueError:
        return {}


def _start_estimate_job(context, key, answers, claims):
    job = uuid.uuid4().hex
    now = int(time.time())
    _put_job(job, {"status": "running", "stage": "Queued", "started": now})
    lam.invoke(FunctionName=context.function_name, InvocationType="Event",
               Payload=json.dumps({"worker": True, "kind": "estimate", "job": job, "key": key,
                                   "answers": answers or {}, "user": claims.get("email"), "started": now}).encode())
    return job


def _start_review_job(context, url, claims):
    job = uuid.uuid4().hex
    now = int(time.time())
    _put_job(job, {"status": "running", "url": url, "started": now})
    lam.invoke(FunctionName=context.function_name, InvocationType="Event",
               Payload=json.dumps({"worker": True, "job": job, "url": url,
                                   "user": claims.get("email"), "started": now}).encode())
    return job


def _summary_for(key):
    if key in chat._CACHE:
        return chat._CACHE[key]
    data = s3.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    filename = key.rsplit("/", 1)[-1]
    try:
        d = digest.build_digest(data, filename)
        if d["kind"] == "server_inventory":
            kind, servers = sizing.parse_inventory(data, filename)
            text = "INVENTORY TYPE: server inventory (RVTools / server list)\n" + chat.inventory_summary(kind, servers, filename)
        else:
            label = "cloud bill / cost or usage export" if d["kind"] == "billing" else "other table"
            text = f"INVENTORY TYPE: {label}\n" + "\n".join(d["detail"].splitlines()[:90])[:14000]
    except Exception as e:
        text = (f"File: {filename}. Could not read it: {e}. Ask the user to upload an .xlsx or .csv "
                "(RVTools, server list, cloud bill or usage report).")
    chat._CACHE[key] = text
    return text


def handler(event, context):
    if event.get("worker"):
        _worker(event)
        return {"ok": True}

    route = event.get("routeKey", "")
    claims = (event.get("requestContext", {}).get("authorizer", {}) or {}).get("jwt", {}).get("claims", {})

    if route == "GET /":
        page = (HTML.replace("__POOL_ID__", os.environ["USER_POOL_ID"])
                    .replace("__CLIENT_ID__", os.environ["CLIENT_ID"])
                    .replace("__REGION__", os.environ.get("AWS_REGION", "us-east-1"))
                    .replace("__MODEL__", MODEL_ID))
        return _resp(200, page, "text/html; charset=utf-8")

    if route == "POST /review":
        raw = event.get("body") or "{}"
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw).decode()
        try:
            url = (json.loads(raw).get("url") or "").strip()
        except ValueError:
            url = ""
        if not url.startswith("https://") or "id=" not in url:
            return _resp(400, {"error": "Paste an AWS Pricing Calculator share link that contains ?id="})
        job = uuid.uuid4().hex
        now = int(time.time())
        _put_job(job, {"status": "running", "url": url, "started": now})
        lam.invoke(
            FunctionName=context.function_name,
            InvocationType="Event",
            Payload=json.dumps({"worker": True, "job": job, "url": url,
                                "user": claims.get("email"), "started": now}).encode(),
        )
        return _resp(202, {"job": job})

    if route == "POST /upload-url":
        body = _json_body(event)
        name = os.path.basename(str(body.get("filename") or "inventory.xlsx"))[:120]
        if not name.lower().endswith((".xlsx", ".xlsm", ".csv")):
            return _resp(400, {"error": "Upload an .xlsx or .csv file"})
        key = f"uploads/{uuid.uuid4().hex}/{name}"
        url = s3.generate_presigned_url("put_object", Params={"Bucket": BUCKET, "Key": key}, ExpiresIn=900)
        return _resp(200, {"upload_url": url, "key": key})

    if route == "POST /estimate":
        body = _json_body(event)
        key = str(body.get("key") or "")
        if not key.startswith("uploads/") or ".." in key:
            return _resp(400, {"error": "Missing or invalid upload key"})
        job = uuid.uuid4().hex
        now = int(time.time())
        _put_job(job, {"status": "running", "stage": "Queued", "started": now})
        lam.invoke(FunctionName=context.function_name, InvocationType="Event",
                   Payload=json.dumps({"worker": True, "kind": "estimate", "job": job, "key": key,
                                       "answers": body.get("answers") or {}, "user": claims.get("email"),
                                       "started": now}).encode())
        return _resp(202, {"job": job})

    if route == "POST /chat":
        body = _json_body(event)
        if body.get("op"):                       # chat history operations ride on the existing chat route
            try:
                status, payload = sessions.handle(str(body["op"]), body, claims, s3, BUCKET)
            except (ValueError, PermissionError) as e:
                status, payload = 400, {"error": str(e)}
            return _resp(status, payload)
        key = str(body.get("key") or "")
        if key and (not key.startswith("uploads/") or ".." in key):
            return _resp(400, {"error": "Invalid upload key"})
        history = body.get("messages") or []
        if not isinstance(history, list):
            return _resp(400, {"error": "messages must be a list"})
        # answer in the background: no 30-second API Gateway limit, cold starts and slow model replies are fine
        cjob = uuid.uuid4().hex
        now = int(time.time())
        _put_job(cjob, {"status": "running", "kind": "chat", "started": now})
        lam.invoke(FunctionName=context.function_name, InvocationType="Event",
                   Payload=json.dumps({"worker": True, "kind": "chat", "job": cjob, "key": key,
                                       "messages": history[-40:], "user": claims.get("email"),
                                       "started": now}).encode())
        return _resp(202, {"chat_job": cjob})

    if route == "GET /review/{id}":
        job = (event.get("pathParameters") or {}).get("id", "")
        if not job.isalnum() or len(job) > 64:
            return _resp(400, {"error": "Invalid job id"})
        try:
            obj = s3.get_object(Bucket=BUCKET, Key=f"jobs/{job}.json")
        except ClientError as e:
            if e.response["Error"]["Code"] in ("NoSuchKey", "404"):
                return _resp(404, {"error": "Job not found"})
            raise
        return _resp(200, obj["Body"].read().decode())

    return _resp(404, {"error": "Not found"})
