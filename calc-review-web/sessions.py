"""Per-user chat history (chats + the BOQs/estimates they produced).

Stored in the jobs bucket under jobs/sessions/<user>/ (the web role can already read/write jobs/*, and the bucket keeps
jobs/ for 90 days). Each user has an index.json for the history list and one <session-id>.json per chat.
"""
import json
import re
import time

MAX_BYTES = 3 * 1024 * 1024
MAX_SESSIONS = 200


def _user_dir(claims):
    uid = str(claims.get("sub") or claims.get("email") or "").strip()
    uid = re.sub(r"[^A-Za-z0-9@._-]", "_", uid)[:128]
    if not uid:
        raise PermissionError("Not signed in")
    return f"jobs/sessions/{uid}/"


def _valid_id(sid):
    sid = str(sid or "")
    if not re.fullmatch(r"[A-Za-z0-9]{8,64}", sid):
        raise ValueError("Invalid session id")
    return sid


def _get(s3, bucket, key, default):
    try:
        return json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
    except Exception as e:  # missing object -> default
        code = getattr(e, "response", {}).get("Error", {}).get("Code", "") if hasattr(e, "response") else ""
        if code in ("NoSuchKey", "404", "") or isinstance(e, (KeyError, ValueError)):
            return default
        raise


def _put(s3, bucket, key, obj):
    s3.put_object(Bucket=bucket, Key=key, Body=json.dumps(obj).encode(), ContentType="application/json")


def handle(op, body, claims, s3, bucket):
    """Returns (status, payload)."""
    base = _user_dir(claims)
    index_key = base + "index.json"
    if op == "sessions_list":
        idx = _get(s3, bucket, index_key, [])
        return 200, {"sessions": idx[:MAX_SESSIONS]}

    if op == "session_get":
        sid = _valid_id(body.get("id"))
        doc = _get(s3, bucket, f"{base}{sid}.json", None)
        if not doc or doc.get("deleted"):
            return 404, {"error": "Chat not found (it may be older than 90 days)"}
        return 200, {"session": doc}

    if op == "session_save":
        sess = body.get("session") or {}
        sid = _valid_id(sess.get("id"))
        raw = json.dumps(sess)
        if len(raw) > MAX_BYTES:
            return 413, {"error": "This chat is too large to save; start a new chat"}
        now = int(time.time())
        old = _get(s3, bucket, f"{base}{sid}.json", {}) or {}
        title = (str(sess.get("title") or "").strip() or "Untitled chat")[:80]
        doc = {"id": sid, "title": title, "created": old.get("created") or sess.get("created") or now, "updated": now,
               "messages": [{"role": "assistant" if m.get("role") == "assistant" else "user", "text": str(m.get("text") or "")[:20000]}
                            for m in (sess.get("messages") or []) if isinstance(m, dict)][-200:],
               "upload": sess.get("upload") if isinstance(sess.get("upload"), dict) else None,
               "results": [r for r in (sess.get("results") or []) if isinstance(r, dict)][-30:]}
        _put(s3, bucket, f"{base}{sid}.json", doc)
        idx = [x for x in _get(s3, bucket, index_key, []) if x.get("id") != sid]
        idx.insert(0, {"id": sid, "title": title, "updated": now, "created": doc["created"],
                       "estimates": len(doc["results"]),
                       "file": (doc["upload"] or {}).get("name")})
        _put(s3, bucket, index_key, idx[:MAX_SESSIONS])
        return 200, {"ok": True, "updated": now}

    if op == "session_delete":
        sid = _valid_id(body.get("id"))
        _put(s3, bucket, f"{base}{sid}.json", {"id": sid, "deleted": True})
        idx = [x for x in _get(s3, bucket, index_key, []) if x.get("id") != sid]
        _put(s3, bucket, index_key, idx)
        return 200, {"ok": True}

    return 400, {"error": "Unknown operation"}
