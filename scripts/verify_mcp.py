#!/usr/bin/env python3
"""Functional verification of the Muster MCP server over real stdio JSON-RPC.

Sequences each request->response (waits for the matching id before sending the
next) so we can assert ordered behaviour: dedup (no re-execution), hard budget
tracking, blackboard retention, worker status, and conflict resolution.
"""
import json
import select
import subprocess
import sys

BIN = sys.argv[1] if len(sys.argv) > 1 else "target/release/muster-mcp"

proc = subprocess.Popen(
    [BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    text=True, bufsize=1,
)

_id = 0
passed = 0
failed = 0


def check(label, cond, detail=""):
    global passed, failed
    mark = "PASS" if cond else "FAIL"
    if cond:
        passed += 1
    else:
        failed += 1
    print(f"  [{mark}] {label}" + (f"  ({detail})" if detail else ""))


def send(method, params=None, notify=False):
    global _id
    msg = {"jsonrpc": "2.0", "method": method}
    if params is not None:
        msg["params"] = params
    if not notify:
        _id += 1
        msg["id"] = _id
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return None if notify else _id


def read_result(want_id, timeout=10.0):
    while True:
        r, _, _ = select.select([proc.stdout], [], [], timeout)
        if not r:
            raise TimeoutError(f"no response for id {want_id}")
        line = proc.stdout.readline()
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("id") == want_id:
            if "error" in msg:
                raise RuntimeError(msg["error"])
            return msg["result"]


def call(name, arguments):
    """tools/call -> returns the structuredContent (parsed tool output)."""
    rid = send("tools/call", {"name": name, "arguments": arguments})
    return read_result(rid)["structuredContent"]


# ---- handshake -----------------------------------------------------------
print("HANDSHAKE")
init = read_result(send("initialize", {}))
check("initialize -> serverInfo.name == muster",
      init["serverInfo"]["name"] == "muster", init["serverInfo"]["name"])
send("notifications/initialized", notify=True)
tools = read_result(send("tools/list"))["tools"]
names = {t["name"] for t in tools}
expected = {"orchestrate.spawn", "orchestrate.status", "orchestrate.submit",
            "orchestrate.resolve", "blackboard.read", "blackboard.write",
            "budget.query"}
check("tools/list exposes all 7 tools", names == expected, ",".join(sorted(names)))

# ---- spawn ---------------------------------------------------------------
print("SPAWN / STATUS")
spawned = call("orchestrate.spawn", {"count": 3})["spawned"]
check("spawn(3) -> 3 worker ids", spawned == [1, 2, 3], str(spawned))
st = call("orchestrate.status", {})["workers"]
check("status lists 3 workers", len(st) == 3, f"{len(st)} workers")

# ---- submit + DEDUP proof -----------------------------------------------
print("SUBMIT + DEDUP")
r1 = call("orchestrate.submit", {"payload": {"prompt": "alpha"}})
check("submit(alpha) echoes prompt", r1["payload"]["content"] == "echo: alpha", r1["payload"]["content"])
check("submit(alpha) has nonzero cost", r1["cost"] > 0, f"cost={r1['cost']}")
committed_1 = call("budget.query", {})["global_committed"]

# Re-submit identical content: must be served from cache, NOT re-executed.
r1b = call("orchestrate.submit", {"payload": {"prompt": "alpha"}})
committed_2 = call("budget.query", {})["global_committed"]
check("duplicate submit returns same result", r1b["payload"] == r1["payload"])
check("duplicate submit spent ZERO extra tokens (dedup)",
      committed_2 == committed_1, f"{committed_1} -> {committed_2}")

# A different content does spend more.
r2 = call("orchestrate.submit", {"payload": {"prompt": "beta"}})
committed_3 = call("budget.query", {})["global_committed"]
check("distinct submit increases committed", committed_3 > committed_2, f"{committed_2} -> {committed_3}")

# Worker completion count == distinct executions (alpha + beta = 2), proving the
# duplicate never ran on a worker.
st2 = call("orchestrate.status", {})["workers"]
total_completed = sum(w["completed"] for w in st2)
check("workers completed == 2 distinct (dup never executed)", total_completed == 2, f"completed={total_completed}")

# ---- blackboard retention -----------------------------------------------
print("BLACKBOARD RETENTION")
wr_d = call("blackboard.write", {"key": "decision-1", "value": "use postgres", "author": 1, "kind": "decision"})
check("durable write -> stored", wr_d.get("outcome") == "stored", str(wr_d))
wr_t = call("blackboard.write", {"key": "raw-dump", "value": "HTTP/1.1 200 ...", "author": 1, "kind": "tool_output"})
check("re-fetchable write -> discarded", wr_t.get("outcome") == "discarded", str(wr_t))
entries = call("blackboard.read", {})["entries"]
keys = {e["key"] for e in entries}
check("durable key present", "decision-1" in keys, ",".join(sorted(keys)))
check("re-fetchable key NOT persisted", "raw-dump" not in keys)
check("worker findings auto-persisted", any(k.startswith("result:") for k in keys), ",".join(sorted(keys)))

# ---- budget snapshot shape ----------------------------------------------
print("BUDGET")
b = call("budget.query", {})
check("budget reserved fully reconciled (0 in-flight)", b["global_reserved"] == 0, f"reserved={b['global_reserved']}")
check("committed within hard cap", b["global_committed"] <= b["global_cap"], f"{b['global_committed']}/{b['global_cap']}")
check("per-worker budgets reported", len(b["workers"]) == 3, f"{len(b['workers'])} workers")

# ---- conflict resolution -------------------------------------------------
print("RESOLVE")
res = call("orchestrate.resolve", {"policy": "majority_vote"})["resolutions"]
check("resolve returns one consolidated answer per subtask", len(res) == 2, f"{len(res)} resolutions")
check("each resolution carries provenance", all("provenance" in r for r in res))

# ---- done ----------------------------------------------------------------
proc.stdin.close()
try:
    proc.wait(timeout=5)
except subprocess.TimeoutExpired:
    proc.kill()

print(f"\n{'='*48}\n  RESULT: {passed} passed, {failed} failed\n{'='*48}")
sys.exit(1 if failed else 0)
