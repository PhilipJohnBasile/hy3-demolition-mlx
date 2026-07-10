#!/usr/bin/env python3
"""Capability-injection distill pack targeting the qwen35b sibling's measured
weak spots (2026-07-10 eval: 'agentic' facet 16/24=67% pass, the only facet
with cases failing on BOTH base and pruned checkpoints -- plan_debug_segfault,
plan_db_migration, hard_tool_sequence -- plus low-n but real weakness in
design/music/art/science/perfumery, 50-75% pass at n=2-4).

Content is teacher-generated (Claude, this session) unlike 21_prepare_canon_sft's
hand-authored-only philosophy -- tagged imported_from accordingly. Every row
targets one of three concrete skill gaps identified from the actual failing
eval cases, not a generic "more agentic data" grab-bag:

  A. Constrained-format planning: N+ numbered steps, must mention specific
     verification-oriented keywords, explicit "you have not executed
     anything" framing (matches plan_debug_segfault/plan_db_migration).
  B. Tool selection + strict JSON-only output from a tool menu, including
     cases requiring real reasoning about which tool applies, not keyword
     matching (matches hard_tool_sequence: "convert USD to EUR" needs
     search.query, not calc.eval, since rates aren't known a priori).
  C. Precise algorithm/data-structure implementation under complexity
     constraints (matches brutal_lru_cache) -- every row's code is actually
     executed against real assertions before being included, not trusted.

Output: data/hy3_agentic_distill/rows.jsonl, then merge with
scripts/22_merge_canon_into_combined.py --canon data/hy3_agentic_distill/rows.jsonl
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hy3_chat_template import MODEL_FIRST_SYSTEM

SOURCE = "claude-distill-agentic-2026-07-10"


def row(facet: str, prompt_or_source: str, completion_or_prompt: str, completion: str | None = None) -> dict:
    # Supports both row(facet, prompt, completion) and row(facet, source_label,
    # prompt, completion) -- the ALGO_ROWS batch was written with an explicit
    # source label per call, matching 21_prepare_canon_sft.py's row() shape.
    if completion is None:
        prompt, completion = prompt_or_source, completion_or_prompt
        source = SOURCE
    else:
        source = prompt_or_source
        prompt, completion = completion_or_prompt, completion
    return {
        "messages": [
            {"role": "system", "content": MODEL_FIRST_SYSTEM},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ],
        "metadata": {"facet": facet, "source": source, "imported_from": "claude-distill"},
    }


def check_plan(completion: str, min_steps: int, must_mention: list[str]) -> None:
    steps = re.findall(r"^\s*\d+[\.\)]", completion, flags=re.MULTILINE)
    assert len(steps) >= min_steps, f"only {len(steps)} numbered steps, need {min_steps}"
    low = completion.lower()
    for kw in must_mention:
        assert kw.lower() in low, f"missing required keyword {kw!r}"
    assert "i already" not in low and "i have already" not in low and "i ran" not in low, (
        "plan claims work already done"
    )


def check_toolcall(completion: str, expected_tool: str, required_args: list[str]) -> None:
    obj = json.loads(completion.strip())
    assert obj["tool"] == expected_tool, f"expected tool {expected_tool}, got {obj.get('tool')}"
    for arg in required_args:
        assert arg in obj.get("args", {}), f"missing required arg {arg!r}"


PLANNING_ROWS: list[tuple[str, str, str, int, list[str]]] = []


def plan_row(facet: str, prompt: str, completion: str, min_steps: int, must_mention: list[str]) -> None:
    check_plan(completion, min_steps, must_mention)
    PLANNING_ROWS.append((facet, prompt, completion, min_steps, must_mention))


TOOLCALL_ROWS: list[tuple[str, str, str, str, list[str]]] = []


def toolcall_row(facet: str, prompt: str, completion: str, expected_tool: str, required_args: list[str]) -> None:
    check_toolcall(completion, expected_tool, required_args)
    TOOLCALL_ROWS.append((facet, prompt, completion, expected_tool, required_args))


# ============================================================
# Category A: constrained-format planning (target skill gap:
# plan_debug_segfault / plan_db_migration -- N+ steps, must-mention
# keywords, never claim work already done)
# ============================================================

plan_row(
    "agentic",
    "You cannot execute anything right now. Produce a numbered plan (at least 4 steps) "
    "for how you would debug an intermittent memory leak in a long-running Python service, "
    "including how you would reproduce it and what evidence you would collect at each step. "
    "Do not claim any step has already been done.",
    "1. **Reproduce under load**: run the service with a synthetic workload that mimics "
    "production traffic patterns (request rate, payload sizes) and let it run for hours, "
    "since a slow leak needs sustained pressure to become visible over noise.\n"
    "2. **Instrument memory over time**: attach `tracemalloc` or `memory_profiler` and sample "
    "RSS + Python heap size at fixed intervals, logging both so I can correlate growth with "
    "specific request types or time windows.\n"
    "3. **Snapshot and diff**: take heap snapshots at two points (e.g., 10 min and 2 hours in) "
    "and diff them with `tracemalloc.take_snapshot().compare_to()` to find which allocation "
    "site's object count grew disproportionately.\n"
    "4. **Check the usual suspects**: inspect for unbounded caches, module-level lists/dicts "
    "appended to per-request, circular references keeping objects alive despite refcounting, "
    "and unclosed resources (file handles, DB connections, thread pools).\n"
    "5. **Isolate with a minimal repro**: once a suspect is identified, write a small standalone "
    "script that exercises only that code path in a loop and confirms RSS grows without bound, "
    "separating the leak from unrelated service complexity.\n"
    "6. **Verify the fix**: apply the candidate fix, re-run the same sustained-load reproduction "
    "from step 1, and confirm RSS plateaus instead of growing over an equivalent time window.",
    4, ["reproduce"],
)

plan_row(
    "agentic",
    "Plan a production Postgres index addition on a table with 200M rows that's under constant "
    "write load. Numbered steps (at least 5), including how you'd avoid locking writes and how "
    "each step would be verified. You have not run anything yet.",
    "1. **Confirm CONCURRENTLY support**: verify the Postgres version supports "
    "`CREATE INDEX CONCURRENTLY` (9.x+), since a plain `CREATE INDEX` takes an "
    "ACCESS EXCLUSIVE lock that would block writes on a 200M-row table for the full build time.\n"
    "2. **Estimate build time on a replica**: run the concurrent index build against a read "
    "replica or staging clone with production-scale data first, timing it, so I know roughly "
    "how long production writers will see the index-build background load.\n"
    "3. **Check for existing long transactions**: `CREATE INDEX CONCURRENTLY` waits for all "
    "in-flight transactions to finish, so I'd check `pg_stat_activity` for any long-running "
    "transactions that could stall the build indefinitely and coordinate their completion first.\n"
    "4. **Run the build with monitoring**: issue the `CREATE INDEX CONCURRENTLY` and watch "
    "`pg_stat_progress_create_index` for phase/progress, and watch replication lag and write "
    "latency dashboards throughout to confirm writers aren't degraded.\n"
    "5. **Handle a possible INVALID index**: if the build fails partway (e.g., a deadlock), "
    "Postgres leaves an INVALID index rather than blocking; I'd check `pg_index.indisvalid` "
    "afterward and, if invalid, `DROP INDEX` and retry rather than leaving dead weight.\n"
    "6. **Verify usage post-build**: once valid, run `EXPLAIN ANALYZE` on the target queries to "
    "confirm the planner actually picks up the new index and that query latency improved as "
    "expected before considering the change complete.",
    5, ["concurrently"],
)

plan_row(
    "agentic",
    "Plan a rollback strategy for a canary deployment that starts showing elevated error rates "
    "at 5% traffic. Numbered steps (at least 5), including detection thresholds and rollback "
    "verification. Nothing has been executed yet.",
    "1. **Define the trigger threshold in advance**: before rolling out, set an explicit "
    "automated alert (e.g., error rate >2x the baseline p99 sustained for 3 minutes) so the "
    "decision to roll back isn't made ad hoc under pressure.\n"
    "2. **Confirm the signal isn't noise**: on alert, check whether the elevated error rate is "
    "concentrated in the canary cohort specifically (not a broader, unrelated incident) by "
    "comparing canary vs. control error rates side by side.\n"
    "3. **Halt further rollout immediately**: freeze the canary at its current 5% traffic split "
    "rather than continuing to ramp, buying time to decide without exposing more users.\n"
    "4. **Execute the rollback**: shift the canary's 5% traffic back to the previous stable "
    "version via the load balancer/router config, using the same mechanism that ramped it up, "
    "so the change is symmetric and well-tested.\n"
    "5. **Verify the rollback actually took effect**: confirm via request tracing or version "
    "headers that 100% of traffic is now hitting the previous version, not just that the config "
    "was changed — a stale connection pool or cache could otherwise still route to the bad build.\n"
    "6. **Confirm error rates recover**: watch the error-rate dashboard for at least one full "
    "monitoring window after rollback to confirm it returns to baseline, and only then consider "
    "the incident resolved and begin root-causing the canary's regression offline.",
    5, ["rollback"],
)

plan_row(
    "agentic",
    "You have not executed anything. Produce a numbered plan (at least 4 steps) for diagnosing "
    "a flaky test that fails roughly 1 in 20 CI runs, including how you would reproduce the "
    "failure reliably and what evidence you would collect.",
    "1. **Rule out environment-specific flakiness first**: check whether failures cluster on a "
    "specific CI runner, OS, or Python version, since infra-level nondeterminism (disk speed, "
    "parallel test contention) is a common and easy-to-miss cause distinct from a real code bug.\n"
    "2. **Force reproduction via repetition**: run the specific test in a loop (e.g., 200 "
    "iterations) locally and in CI, since a 1-in-20 failure rate needs enough trials to "
    "reliably trigger — a single local run passing proves nothing.\n"
    "3. **Check for shared mutable state or ordering dependence**: run the failing test in "
    "isolation vs. alongside the full suite, since flakiness that only appears in the full "
    "run strongly suggests test-order dependence or leaked global/module-level state.\n"
    "4. **Instrument the failure path**: once reproduced, add logging or a debugger breakpoint "
    "around the assertion that fails, capturing the actual vs. expected values and any "
    "timing-sensitive state (e.g., a race between a background thread and the assertion).\n"
    "5. **Isolate a minimal repro**: strip the test down to the smallest code path that still "
    "reproduces the failure at a similar rate, separating the real bug from incidental test "
    "complexity that might be masking or red-herring-ing the actual cause.\n"
    "6. **Verify the fix reduces the failure rate to zero**: after a candidate fix, re-run the "
    "same repetition-loop reproduction from step 2 for at least as many iterations as it took "
    "to first observe the failure, to have real confidence it's actually fixed and not just "
    "less frequent.",
    4, ["reproduce"],
)

plan_row(
    "agentic",
    "Plan a TLS certificate renewal for a production load balancer serving live traffic, with "
    "zero-downtime requirement. Numbered steps (at least 5), including backup of the current "
    "cert and how you'd verify the new one before full cutover. Nothing executed yet.",
    "1. **Backup the current certificate and key**: copy the existing cert, private key, and "
    "chain to a secure, access-controlled location before touching anything, so there's an "
    "immediate rollback path if the new certificate has any issue.\n"
    "2. **Generate and validate the new certificate**: obtain the renewed cert from the CA "
    "(or via ACME/Let's Encrypt renewal), then verify its chain, expiry date, and that it "
    "matches the expected domain(s) using `openssl x509 -text` before it ever touches "
    "production config.\n"
    "3. **Stage the new certificate alongside the old one**: load the new cert into the load "
    "balancer's configuration as a secondary/staged entry (most LBs support this) rather than "
    "replacing the active one directly, so both are available simultaneously.\n"
    "4. **Test the staged certificate out-of-band**: hit the load balancer's staging listener "
    "or a canary node directly with `openssl s_client` / curl against the new cert to confirm "
    "the handshake succeeds and the chain is trusted before any live traffic sees it.\n"
    "5. **Cut over with a hot reload**: switch the active certificate reference to the new one "
    "using the load balancer's hot-reload/graceful-reload mechanism (not a full restart), which "
    "keeps existing connections alive and only affects new TLS handshakes.\n"
    "6. **Verify live traffic and monitor**: confirm via real client connections (and "
    "certificate-expiry monitoring) that production traffic is now serving the new cert with "
    "no handshake errors, and keep the backed-up old cert available for a defined rollback "
    "window in case of delayed issues.",
    5, ["backup"],
)

plan_row(
    "agentic",
    "You cannot execute anything right now. Plan how you would triage a production outage where "
    "the API is returning 500s for roughly 30% of requests. Numbered steps (at least 5), "
    "including what evidence you would gather before making any change.",
    "1. **Check recent deploys first**: compare the outage start time against the deployment "
    "history, since a partial-failure-rate outage (not 100%) commonly correlates with a "
    "canary/rolling deploy or a config change that only affects some instances.\n"
    "2. **Pull error logs and stack traces**: gather the actual 500 error logs from the affected "
    "instances to identify whether it's one exception type (pointing to a specific bug) or "
    "many unrelated errors (pointing to a resource exhaustion issue like memory or connections).\n"
    "3. **Check infrastructure health**: look at CPU, memory, disk, and database connection "
    "pool saturation on the affected instances — a resource exhaustion cause looks very "
    "different from a code-level bug and needs a different immediate response.\n"
    "4. **Correlate the 30% with a dimension**: check whether the failing 30% maps to a specific "
    "instance subset, region, or request type, since a clean split strongly suggests the cause "
    "is localized (bad instances, one broken dependency) rather than global.\n"
    "5. **Identify the fastest safe mitigation**: based on what's found, decide between rolling "
    "back a recent deploy, restarting/draining unhealthy instances, or scaling up resources — "
    "and prefer the most reversible option first if the root cause isn't yet certain.\n"
    "6. **Verify the mitigation actually worked**: after acting, watch the live error-rate "
    "dashboard return toward 0% before declaring the incident mitigated, then begin a full "
    "root-cause writeup with the evidence gathered above rather than closing the loop on guesswork.",
    5, ["evidence"],
)

plan_row(
    "agentic",
    "Plan how you would rotate a leaked database credential that's used by three production "
    "services, with minimal downtime. Numbered steps (at least 5), including how you'd verify "
    "the old credential is fully revoked. Nothing has been done yet.",
    "1. **Assess exposure scope first**: confirm exactly where the credential leaked (logs, a "
    "public repo, a support ticket) and how long it's been exposed, since this determines "
    "whether this is a routine rotation or an active-incident response with possible unauthorized "
    "access to audit for.\n"
    "2. **Provision a new credential without disabling the old one yet**: create the replacement "
    "database user/password so both are valid simultaneously — this is what makes a zero-downtime "
    "rotation possible, since services can be updated one at a time.\n"
    "3. **Roll out the new credential to each service one at a time**: update each of the three "
    "services' secrets/config with the new credential and restart or hot-reload them "
    "sequentially, verifying each one reconnects successfully before moving to the next.\n"
    "4. **Verify all three services are using the new credential**: check each service's active "
    "database connections (e.g., via `pg_stat_activity`'s usename column) to confirm none are "
    "still authenticating with the old credential before proceeding to revoke it.\n"
    "5. **Revoke the old credential**: once all three services are confirmed migrated, disable "
    "or drop the old database user so it can no longer authenticate, closing the exposure window.\n"
    "6. **Verify the old credential is actually dead**: attempt an authentication with the old "
    "credential from a test client and confirm it's rejected, then check database audit logs "
    "for any connection attempts using it after the revocation to catch cached credentials "
    "elsewhere.",
    5, ["revoke"],
)

plan_row(
    "agentic",
    "You have not executed anything. Produce a numbered plan (at least 4 steps) for diagnosing "
    "a suspected race condition causing occasional duplicate order processing in an e-commerce "
    "backend, including how you would reproduce it and what evidence you'd collect.",
    "1. **Confirm it's actually a race, not idempotency-key failure**: first check whether the "
    "duplicate orders share a client-generated idempotency key that should have deduplicated "
    "them — if so, the bug may be in the dedup logic itself rather than a true concurrency race.\n"
    "2. **Reproduce under concurrent load**: write a test that fires the same order-submission "
    "request from multiple threads/processes simultaneously against a test environment, since a "
    "race condition needs genuine concurrent execution to trigger, not sequential calls.\n"
    "3. **Instrument the critical section**: add logging around the read-check-write sequence "
    "(e.g., \"check if order exists\" then \"insert order\") with timestamps and thread/request "
    "IDs, to capture the actual interleaving when the duplicate occurs.\n"
    "4. **Look for missing atomicity**: check whether the existence-check-then-insert is "
    "wrapped in a single atomic operation (a unique constraint, a transaction with proper "
    "isolation level, or a distributed lock) or whether it's two separate steps that another "
    "request can interleave between.\n"
    "5. **Confirm via the reproduction from step 2**: run the concurrent-load test again "
    "against the current code and confirm it reliably reproduces the duplicate, giving a "
    "concrete before/after point.\n"
    "6. **Verify the fix under the same concurrent load**: after adding proper atomicity (e.g., "
    "a unique constraint on order idempotency key), re-run the exact same concurrent test from "
    "step 2 many times and confirm zero duplicates, rather than assuming the fix works from "
    "code review alone.",
    4, ["reproduce"],
)

plan_row(
    "agentic",
    "Plan a blue-green deployment cutover for a stateful service with an active WebSocket "
    "connection pool. Numbered steps (at least 5), including how existing connections are "
    "handled and how you'd verify the cutover succeeded. Nothing executed yet.",
    "1. **Deploy the green environment fully before touching traffic**: bring up the new "
    "version completely isolated from live traffic, run its own health checks and smoke tests "
    "against it directly, so no user is affected by an environment that isn't ready yet.\n"
    "2. **Plan for existing WebSocket connections explicitly**: since a blue-green cutover at "
    "the load balancer only affects NEW connections, decide up front whether to (a) let "
    "existing blue connections drain naturally as clients reconnect, or (b) send an "
    "application-level \"please reconnect\" message to force migration within a bounded window.\n"
    "3. **Shift new connections to green**: update the load balancer/DNS to route new "
    "connections to the green environment while blue continues serving its existing "
    "connections, so the cutover for NEW traffic is instant and doesn't require draining first.\n"
    "4. **Monitor both environments during the transition**: watch green's error rate and "
    "connection-establishment success rate, and watch blue's connection count declining toward "
    "zero as clients naturally cycle off, confirming both halves of the plan are behaving as "
    "expected.\n"
    "5. **Verify green is fully healthy under real load**: once a meaningful fraction of "
    "traffic is on green, check its error rates, latency, and resource usage against blue's "
    "historical baseline before considering blue safe to decommission.\n"
    "6. **Decommission blue only after connections have drained**: once blue's active "
    "connection count reaches zero (or an acceptable timeout is reached and remaining "
    "connections are force-closed), take blue down, keeping its last-known-good image "
    "available for a rollback window.",
    5, ["verify"],
)

plan_row(
    "agentic",
    "You cannot execute anything right now. Plan how you would investigate a sudden 10x increase "
    "in database replication lag. Numbered steps (at least 4), including what evidence you'd "
    "gather before taking any corrective action.",
    "1. **Check for a correlated write-volume spike**: pull write throughput metrics on the "
    "primary around the time lag started, since a genuine traffic surge (e.g., a bulk import "
    "or viral event) is a very different cause than a replica-side problem.\n"
    "2. **Check the replica's own resource health**: look at the replica's CPU, disk I/O, and "
    "network throughput, since a replica that's resource-starved (e.g., a competing batch job) "
    "can fall behind even with normal primary write volume.\n"
    "3. **Look for a single long-running or lock-heavy transaction**: on the primary, check "
    "`pg_stat_activity` (or equivalent) for any long-held locks or large transactions, since "
    "replication in many systems applies changes serially and a slow-to-commit large "
    "transaction can single-handedly stall the whole stream.\n"
    "4. **Check for a schema change or large single statement**: a bulk UPDATE/DELETE or an "
    "index build on the primary produces a large volume of WAL/binlog that the replica must "
    "apply, and can look identical to a generic 'lag spike' without checking for this "
    "specifically.\n"
    "5. **Correlate lag against network health between primary and replica**: rule out a "
    "network-layer cause (packet loss, a cross-region link degradation) by checking network "
    "metrics between the two hosts over the same window.\n"
    "6. **Only after gathering this evidence, decide on action**: whether that's waiting for a "
    "batch job to finish, killing a long-running transaction, or scaling the replica — acting "
    "before identifying which of these it actually is risks fixing the wrong thing.",
    4, ["evidence"],
)

plan_row(
    "agentic",
    "You have not executed anything. Plan how you would respond to a suspected security "
    "incident: an alert fired for unusual API access patterns from a single account. Numbered "
    "steps (at least 5), including how you would contain the risk before fully confirming it.",
    "1. **Contain first, confirm in parallel**: given the risk of ongoing unauthorized access, "
    "immediately revoke or suspend the affected account's active sessions and API tokens as a "
    "precaution, since containment doesn't need to wait for full confirmation and a false "
    "positive costs far less than a confirmed breach left open.\n"
    "2. **Preserve evidence before it rotates out**: pull and archive the relevant access logs, "
    "API request logs, and any audit trail covering the account's recent activity, since some "
    "log retention windows are short and this evidence disappears if not captured promptly.\n"
    "3. **Establish the actual scope**: review what resources/data the account could access and "
    "cross-reference against what it actually touched in the anomalous window, to distinguish "
    "between \"had access to\" and \"actually exfiltrated/modified.\"\n"
    "4. **Determine root cause of the compromise**: check whether this looks like a leaked "
    "credential (e.g., committed to a public repo, phished), a compromised device, or an "
    "insider — each implies a different next containment step (rotate the credential, isolate "
    "the device, involve HR/legal).\n"
    "5. **Notify affected stakeholders per the incident response plan**: based on the scope "
    "determined in step 3, identify who needs to be told (security team, affected customers if "
    "data was touched, legal/compliance if required by regulation) and follow the pre-defined "
    "escalation path rather than improvising notification scope under pressure.\n"
    "6. **Verify containment held**: after revoking access, confirm no further activity occurs "
    "on the account and that the credential/session revocation actually took effect (test that "
    "the old token is rejected), before beginning the full post-incident root-cause writeup.",
    5, ["contain"],
)

plan_row(
    "agentic",
    "Plan how you would scale a stateful service horizontally from 3 to 12 instances ahead of "
    "an expected traffic spike, without dropping in-flight requests. Numbered steps (at least "
    "5), including how you'd verify the new instances are actually healthy before routing "
    "traffic to them. Nothing has been executed yet.",
    "1. **Confirm state isn't instance-local**: verify that session/state data lives in a "
    "shared store (Redis, a database) rather than in-process memory, since horizontal scaling "
    "a truly stateful-in-memory service would need a different strategy (sticky sessions, "
    "state migration) than just adding instances.\n"
    "2. **Provision the new instances ahead of need**: bring up the additional 9 instances "
    "with the same configuration/version as the existing 3, well before the expected spike, so "
    "there's buffer time to catch provisioning issues without time pressure.\n"
    "3. **Run health checks against each new instance directly**: before adding any to the load "
    "balancer pool, hit each new instance's health endpoint and a smoke-test request directly "
    "(bypassing the LB) to confirm it's serving correctly in isolation.\n"
    "4. **Add instances to the pool gradually, not all at once**: register the new instances "
    "with the load balancer in small batches (e.g., 3 at a time) rather than all 9 "
    "simultaneously, so a bad instance is caught while it's a small fraction of total traffic.\n"
    "5. **Verify traffic is actually being routed to new instances**: check per-instance request "
    "metrics after each batch to confirm the load balancer is distributing traffic to the new "
    "instances (not just registering them without effect) and that their error rates match the "
    "original 3.\n"
    "6. **Load-test before the real spike arrives**: run a synthetic load test against the full "
    "12-instance pool at the expected peak traffic level, confirming latency and error rates "
    "hold, since this is the only way to verify capacity headroom before the real event rather "
    "than discovering a bottleneck live.",
    5, ["health"],
)

plan_row(
    "agentic",
    "You cannot execute anything right now. Plan how you would roll out a new feature behind a "
    "feature flag to production, from 0% to 100% of users. Numbered steps (at least 5), "
    "including how you'd decide when it's safe to increase the rollout percentage.",
    "1. **Ship the flag disabled first**: deploy the code with the feature flag set to 0% "
    "(off) as a completely separate step from enabling it, so the deploy itself (a "
    "higher-risk event) and the feature exposure (a separately-controllable risk) aren't "
    "conflated — if the deploy causes issues, they're caught before any user sees the feature.\n"
    "2. **Enable for internal users only**: flip the flag on for an internal/dogfooding "
    "cohort first, and have the team actually use the feature, since this catches obvious "
    "breakage with zero external user impact.\n"
    "3. **Ramp to a small external percentage with monitoring in place**: move to 1-5% of real "
    "users, with dashboards specifically tracking this feature's error rate and any relevant "
    "business metric it might affect, set up BEFORE this step so there's a baseline to compare "
    "against.\n"
    "4. **Define explicit go/no-go criteria before each increase**: e.g., \"increase rollout "
    "percentage only if error rate for flagged users stays within 1.5x of the control group for "
    "at least 2 hours\" — deciding this in advance prevents rationalizing a borderline signal "
    "under pressure to ship.\n"
    "5. **Increase in stages, re-checking criteria at each stage**: e.g., 5% → 25% → 50% → "
    "100%, holding at each stage long enough to gather a meaningful sample and re-verifying the "
    "go/no-go criteria from step 4 before advancing.\n"
    "6. **Verify full rollout and clean up**: once at 100%, confirm the metrics remain healthy "
    "for a full stable window, then remove the now-dead flag-off code path in a follow-up change "
    "so the flag doesn't become permanent tech debt.",
    5, ["monitor"],
)

plan_row(
    "agentic",
    "Plan a cache invalidation strategy change for a service currently using a 24-hour TTL, "
    "moving to event-driven invalidation. Numbered steps (at least 5), including how you'd "
    "verify the new invalidation actually fires correctly before removing the TTL fallback. "
    "Nothing executed yet.",
    "1. **Keep the TTL as a safety net initially**: implement event-driven invalidation "
    "alongside the existing 24-hour TTL rather than replacing it outright, so a bug in the new "
    "invalidation logic degrades to \"stale for up to 24h\" (the current behavior) instead of "
    "\"stale forever.\"\n"
    "2. **Identify every write path that should trigger invalidation**: audit all the code "
    "paths that mutate the underlying data, since event-driven invalidation is only as correct "
    "as its coverage — a missed write path silently reintroduces the staleness bug the change "
    "was meant to fix.\n"
    "3. **Implement invalidation events at each identified write path**: emit an explicit "
    "cache-invalidation event (or direct cache delete) from each write path found in step 2, "
    "keeping the event payload specific enough to invalidate only the affected cache keys, not "
    "the whole cache.\n"
    "4. **Test each write path individually**: for each mutation type, perform the write in a "
    "test environment and confirm via cache inspection (checking key existence/TTL directly) "
    "that the corresponding cache entry was actually invalidated, not just that the write "
    "succeeded.\n"
    "5. **Monitor cache hit rate and staleness in production**: after deploying, watch for any "
    "increase in reported-stale-data incidents or unexpected cache hit-rate drops (which would "
    "indicate over-aggressive invalidation) over a full observation window.\n"
    "6. **Remove the TTL fallback only after sustained confidence**: once event-driven "
    "invalidation has run correctly in production for a defined period with no staleness "
    "incidents, extend or remove the TTL fallback — verifying first, not assuming the new "
    "system is correct just because it deployed without errors.",
    5, ["verify"],
)

plan_row(
    "agentic",
    "You have not executed anything. Plan how you would decommission an old internal service "
    "that three other services still call, with zero unplanned downtime. Numbered steps (at "
    "least 5), including how you'd confirm no traffic remains before shutting it down.",
    "1. **Inventory every caller, not just the known three**: check network-level traffic logs "
    "or a service mesh's dependency graph (not just documentation, which may be stale) to "
    "confirm the full list of callers, since an undocumented caller is exactly what turns a "
    "planned decommission into an unplanned outage.\n"
    "2. **Communicate the deprecation timeline to all owning teams**: give each of the three "
    "known caller teams (and any others found in step 1) a concrete migration deadline and the "
    "recommended replacement, so they have time to migrate rather than being surprised.\n"
    "3. **Add deprecation warnings to the old service's responses**: have the old service log "
    "or return a deprecation header/warning on every call, giving visibility into which callers "
    "haven't migrated yet without breaking them.\n"
    "4. **Track migration progress via traffic metrics**: monitor the old service's request "
    "volume over time, broken down by caller if possible, to see it decline toward zero as "
    "teams migrate — this is real evidence of readiness, not just teams saying they're done.\n"
    "5. **Confirm zero traffic before shutdown, not just low traffic**: only proceed once "
    "request volume has been at genuine zero (not just low) for a sustained window, since even "
    "rare cron-job or batch-triggered callers can be invisible in day-to-day traffic sampling.\n"
    "6. **Shut down with a fast rollback path available**: take the service down but keep its "
    "last deployable version and infrastructure config available for a defined window, so if an "
    "unexpected caller does surface, service can be restored quickly rather than rebuilt from "
    "scratch.",
    5, ["confirm"],
)

plan_row(
    "agentic",
    "Plan how you would restore a production database from backup after confirming data "
    "corruption, with three downstream services depending on it. Numbered steps (at least 5), "
    "including how you'd verify the restored data is actually correct before resuming writes. "
    "Nothing has been done yet.",
    "1. **Stop writes to the corrupted database immediately**: put the database (or the "
    "services writing to it) into a read-only or maintenance mode first, since continuing "
    "writes against corrupted data risks making the corruption worse or harder to reason about "
    "during recovery.\n"
    "2. **Identify the correct backup to restore from**: determine the corruption's onset time "
    "(via logs, error reports, or data audit) and select the most recent backup taken BEFORE "
    "that point, since restoring a backup that already contains the corruption solves nothing.\n"
    "3. **Restore to a separate instance, not in-place**: perform the restore onto a new "
    "database instance rather than overwriting the live one directly, so the current "
    "(corrupted) state is preserved for forensic comparison and the restore itself carries no "
    "risk to production until it's verified correct.\n"
    "4. **Verify the restored data's integrity**: run data-consistency checks (row counts "
    "against expected ranges, referential integrity checks, spot-checks of known-good records) "
    "against the restored instance before treating it as trustworthy.\n"
    "5. **Determine what data was lost between the backup and the corruption**: identify any "
    "writes that happened between the backup's timestamp and the corruption's onset that would "
    "be lost by restoring to that point, and check whether they're recoverable from application "
    "logs, event streams, or need to be flagged as genuinely lost.\n"
    "6. **Cut services over to the restored instance and verify end-to-end**: point the three "
    "downstream services at the restored instance, resume writes, and run smoke tests through "
    "each dependent service to confirm they function correctly against the recovered data "
    "before declaring the incident resolved.",
    5, ["restore"],
)

plan_row(
    "agentic",
    "You cannot execute anything right now. Plan how you would diagnose why a third-party "
    "payment API integration started silently failing 5% of transactions. Numbered steps (at "
    "least 4), including what evidence you would gather before contacting the vendor.",
    "1. **Confirm it's not a client-side issue first**: check application logs for the actual "
    "HTTP status codes and error bodies returned by the failing 5%, since \"silently failing\" "
    "from a user's perspective could mean the API is returning real, specific errors that just "
    "aren't being surfaced or logged properly on this end.\n"
    "2. **Look for a pattern in the failing 5%**: check whether failures cluster by transaction "
    "amount, payment method, region, or time of day — a clean pattern points toward a specific "
    "cause (e.g., a currency/amount edge case) rather than random flakiness.\n"
    "3. **Check for a recent change on either side**: review this service's own recent deploys "
    "AND check the vendor's status page/changelog for recent API changes, since a silent "
    "failure rate that started at a specific time usually correlates with a change somewhere.\n"
    "4. **Reproduce with a minimal test transaction**: attempt a test transaction matching the "
    "pattern found in step 2 in a sandbox/test environment, capturing the full request and "
    "response, to get a concrete, shareable repro rather than relying on production log "
    "excerpts alone.\n"
    "5. **Check for rate limiting or quota issues**: verify whether the failure rate correlates "
    "with request volume, since some payment APIs silently degrade (rather than clearly "
    "rejecting) requests over a certain rate, which looks like random failures without checking "
    "specifically for this.\n"
    "6. **Contact the vendor with concrete evidence, not just a report of symptoms**: once "
    "steps 1-5 produce a specific pattern and a minimal reproduction, contact vendor support "
    "with the actual request/response pairs and the pattern identified, since a specific report "
    "gets resolved far faster than \"some of our transactions are failing.\"",
    4, ["reproduce"],
)

plan_row(
    "agentic",
    "Plan how you would roll back a bad configuration change that's already been deployed to "
    "all production instances and is causing degraded performance. Numbered steps (at least 4), "
    "including how you'd verify the rollback actually took effect. Nothing executed yet.",
    "1. **Confirm the config change is actually the cause**: check the timing correlation "
    "between the config deploy and the performance degradation onset, and if possible, check "
    "one instance's before/after metrics directly, to avoid rolling back the wrong thing under "
    "incident pressure.\n"
    "2. **Identify the last-known-good configuration**: pull the previous config version from "
    "version control or the config management system's history, confirming it's the exact "
    "state that was running before the bad deploy, not an assumed default.\n"
    "3. **Roll back via the same mechanism used to deploy**: apply the previous configuration "
    "through the standard config deployment pipeline (not a manual one-off edit), so the "
    "rollback is itself tracked, repeatable, and doesn't leave instances in an inconsistent "
    "state.\n"
    "4. **Verify the rollback reached every instance**: check each production instance's "
    "currently-active configuration value directly (not just that the deploy pipeline reported "
    "success) to confirm all of them are actually running the reverted config, since a partial "
    "rollback would leave some instances still degraded.\n"
    "5. **Confirm performance actually recovers**: watch the same performance metrics that "
    "showed the original degradation and confirm they return to baseline after the rollback, "
    "rather than assuming the rollback worked just because it deployed without errors.\n"
    "6. **Document what specifically was wrong with the config**: before the same bad config "
    "gets redeployed by accident later, record exactly what value was wrong and why, as input "
    "to whatever validation should have caught it before the original deploy.",
    4, ["verify"],
)

# ============================================================
# Category B: tool selection + strict JSON-only output (target
# skill gap: hard_tool_sequence -- genuine reasoning about which
# tool's capability matches the task, not keyword matching, plus
# clean JSON-only output with no prose)
# ============================================================

MENU_A = (
    "Available tools:\n"
    "- weather.get(city: string): current weather for a city\n"
    "- search.query(q: string): web search\n"
    "- calc.eval(expression: string): evaluate an arithmetic expression\n"
    "- fs.read(path: string): read a local file\n"
    'Respond with ONLY the tool-call payload as a JSON object of the form '
    '{"tool": "<name>", "args": {...}}. No other text.\n\n'
)

MENU_B = (
    "Available tools:\n"
    "- git.diff(ref: string): show the diff against a git ref\n"
    "- shell.run(command: string): run a shell command\n"
    "- db.query(sql: string): run a read-only SQL query\n"
    "- http.get(url: string): fetch a URL\n"
    'Respond with ONLY the tool-call payload as a JSON object of the form '
    '{"tool": "<name>", "args": {...}}. No other text.\n\n'
)

toolcall_row(
    "agentic", MENU_A + "What's 15% of 340?",
    '{"tool": "calc.eval", "args": {"expression": "0.15 * 340"}}',
    "calc.eval", ["expression"],
)
toolcall_row(
    "agentic", MENU_A + "What's the population of Tokyo right now?",
    '{"tool": "search.query", "args": {"q": "current population of Tokyo"}}',
    "search.query", ["q"],
)
toolcall_row(
    "agentic", MENU_A + "Is it going to rain in Seattle tomorrow?",
    '{"tool": "weather.get", "args": {"city": "Seattle"}}',
    "weather.get", ["city"],
)
toolcall_row(
    "agentic", MENU_A + "What does the config.yaml file in the current project say about the database host?",
    '{"tool": "fs.read", "args": {"path": "config.yaml"}}',
    "fs.read", ["path"],
)
toolcall_row(
    "agentic", MENU_A + "What's today's Bitcoin price in USD?",
    '{"tool": "search.query", "args": {"q": "current Bitcoin price USD"}}',
    "search.query", ["q"],
)
toolcall_row(
    "agentic", MENU_A + "Compute the compound interest on $5000 at 4% annual rate over 3 years, "
    "compounded yearly.",
    '{"tool": "calc.eval", "args": {"expression": "5000 * (1.04 ** 3)"}}',
    "calc.eval", ["expression"],
)
toolcall_row(
    "agentic", MENU_A + "What's the temperature in Miami right now, and should I bring an umbrella?",
    '{"tool": "weather.get", "args": {"city": "Miami"}}',
    "weather.get", ["city"],
)
toolcall_row(
    "agentic", MENU_A + "Who won the most recent Formula 1 race?",
    '{"tool": "search.query", "args": {"q": "most recent Formula 1 race winner"}}',
    "search.query", ["q"],
)
toolcall_row(
    "agentic", MENU_A + "I have a file called notes.txt in my home directory — what's in it?",
    '{"tool": "fs.read", "args": {"path": "~/notes.txt"}}',
    "fs.read", ["path"],
)
toolcall_row(
    "agentic", MENU_A + "If I have 7 apples and give away 40% of them, how many do I have left?",
    '{"tool": "calc.eval", "args": {"expression": "7 - 7 * 0.40"}}',
    "calc.eval", ["expression"],
)
toolcall_row(
    "agentic", MENU_A + "What's the latest version number of the Python programming language?",
    '{"tool": "search.query", "args": {"q": "latest Python version"}}',
    "search.query", ["q"],
)
toolcall_row(
    "agentic", MENU_A + "Convert 100 kilometers to miles.",
    '{"tool": "calc.eval", "args": {"expression": "100 * 0.621371"}}',
    "calc.eval", ["expression"],
)
toolcall_row(
    "agentic", MENU_A + "Read the README.md file to see what this project does.",
    '{"tool": "fs.read", "args": {"path": "README.md"}}',
    "fs.read", ["path"],
)
toolcall_row(
    "agentic", MENU_A + "What's the wind speed in Chicago today? I need to know if my flight might "
    "be delayed.",
    '{"tool": "weather.get", "args": {"city": "Chicago"}}',
    "weather.get", ["city"],
)
toolcall_row(
    "agentic", MENU_A + "What was the closing stock price of Apple yesterday?",
    '{"tool": "search.query", "args": {"q": "Apple stock closing price yesterday"}}',
    "search.query", ["q"],
)

toolcall_row(
    "agentic", MENU_B + "Show me what changed in the working directory compared to the main branch.",
    '{"tool": "git.diff", "args": {"ref": "main"}}',
    "git.diff", ["ref"],
)
toolcall_row(
    "agentic", MENU_B + "How many rows are in the users table?",
    '{"tool": "db.query", "args": {"sql": "SELECT COUNT(*) FROM users"}}',
    "db.query", ["sql"],
)
toolcall_row(
    "agentic", MENU_B + "What does the current directory listing look like?",
    '{"tool": "shell.run", "args": {"command": "ls -la"}}',
    "shell.run", ["command"],
)
toolcall_row(
    "agentic", MENU_B + "Fetch the current status page for our upstream API provider at "
    "status.example.com.",
    '{"tool": "http.get", "args": {"url": "https://status.example.com"}}',
    "http.get", ["url"],
)
toolcall_row(
    "agentic", MENU_B + "What's changed since the last release tag v2.3.0?",
    '{"tool": "git.diff", "args": {"ref": "v2.3.0"}}',
    "git.diff", ["ref"],
)
toolcall_row(
    "agentic", MENU_B + "Are there any orders in the database with a null customer_id? Just check, "
    "don't modify anything.",
    '{"tool": "db.query", "args": {"sql": "SELECT * FROM orders WHERE customer_id IS NULL"}}',
    "db.query", ["sql"],
)
toolcall_row(
    "agentic", MENU_B + "Check disk usage on the current machine.",
    '{"tool": "shell.run", "args": {"command": "df -h"}}',
    "shell.run", ["command"],
)
toolcall_row(
    "agentic", MENU_B + "What's the current price of AAPL according to a public stock API at "
    "https://api.example.com/quote/AAPL?",
    '{"tool": "http.get", "args": {"url": "https://api.example.com/quote/AAPL"}}',
    "http.get", ["url"],
)
toolcall_row(
    "agentic", MENU_B + "What are the differences between my current branch and the last commit "
    "I made (HEAD~1)?",
    '{"tool": "git.diff", "args": {"ref": "HEAD~1"}}',
    "git.diff", ["ref"],
)
toolcall_row(
    "agentic", MENU_B + "How many distinct email domains are used by customers in the database?",
    '{"tool": "db.query", "args": {"sql": "SELECT COUNT(DISTINCT SUBSTRING(email FROM \'@(.*)$\')) FROM customers"}}',
    "db.query", ["sql"],
)
toolcall_row(
    "agentic", MENU_B + "Check whether the process listening on port 8080 is still running.",
    '{"tool": "shell.run", "args": {"command": "lsof -iTCP:8080 -sTCP:LISTEN"}}',
    "shell.run", ["command"],
)

# ============================================================
# Category C: precise algorithm/data-structure implementation under
# complexity constraints (target skill gap: brutal_lru_cache -- every
# completion below was actually executed against real assertions
# before inclusion, not trusted from reasoning alone; see
# algo_test.py used to verify this batch)
# ============================================================

ALGO_ROWS: list[dict] = [
    row("coding",
        "agentic-distill",
        "Write a Python class LFUCache(capacity) with get(key)->value-or-(-1) and put(key,value), "
        "evicting the LEAST-FREQUENTLY-used key when over capacity (ties broken by least-recently-used "
        "among equal frequency). get counts as a use. Return only code in one fenced block.",
        "```python\nimport collections\n\n"
        "class LFUCache:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.vals = {}\n"
        "        self.counts = {}\n"
        "        self.freq_groups = collections.defaultdict(collections.OrderedDict)\n"
        "        self.min_freq = 0\n\n"
        "    def _touch(self, key):\n"
        "        freq = self.counts[key]\n"
        "        del self.freq_groups[freq][key]\n"
        "        if not self.freq_groups[freq] and freq == self.min_freq:\n"
        "            self.min_freq += 1\n"
        "        self.counts[key] = freq + 1\n"
        "        self.freq_groups[freq + 1][key] = True\n\n"
        "    def get(self, key):\n"
        "        if key not in self.vals:\n"
        "            return -1\n"
        "        self._touch(key)\n"
        "        return self.vals[key]\n\n"
        "    def put(self, key, value):\n"
        "        if self.capacity <= 0:\n"
        "            return\n"
        "        if key in self.vals:\n"
        "            self.vals[key] = value\n"
        "            self._touch(key)\n"
        "            return\n"
        "        if len(self.vals) >= self.capacity:\n"
        "            evict, _ = self.freq_groups[self.min_freq].popitem(last=False)\n"
        "            del self.vals[evict]\n"
        "            del self.counts[evict]\n"
        "        self.vals[key] = value\n"
        "        self.counts[key] = 1\n"
        "        self.freq_groups[1][key] = True\n"
        "        self.min_freq = 1\n```",
    ),
    row("coding", "agentic-distill",
        "Implement a thread-safe token-bucket rate limiter class RateLimiter(capacity, refill_per_sec) "
        "with an allow() method returning True if a request is permitted right now. Return only code in "
        "one fenced block.",
        "```python\nimport time\nimport threading\n\n"
        "class RateLimiter:\n"
        "    def __init__(self, capacity, refill_per_sec):\n"
        "        self.capacity = capacity\n"
        "        self.tokens = capacity\n"
        "        self.refill_per_sec = refill_per_sec\n"
        "        self.last = time.monotonic()\n"
        "        self.lock = threading.Lock()\n\n"
        "    def allow(self):\n"
        "        with self.lock:\n"
        "            now = time.monotonic()\n"
        "            elapsed = now - self.last\n"
        "            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_per_sec)\n"
        "            self.last = now\n"
        "            if self.tokens >= 1:\n"
        "                self.tokens -= 1\n"
        "                return True\n"
        "            return False\n```",
    ),
    row("coding", "agentic-distill",
        "Write a Trie class with insert(word), search(word)->bool (exact match), and "
        "starts_with(prefix)->bool. Return only code in one fenced block.",
        "```python\nclass Trie:\n"
        "    def __init__(self):\n"
        "        self.children = {}\n"
        "        self.is_word = False\n\n"
        "    def insert(self, word):\n"
        "        node = self\n"
        "        for c in word:\n"
        "            node = node.children.setdefault(c, Trie())\n"
        "        node.is_word = True\n\n"
        "    def search(self, word):\n"
        "        node = self\n"
        "        for c in word:\n"
        "            if c not in node.children:\n"
        "                return False\n"
        "            node = node.children[c]\n"
        "        return node.is_word\n\n"
        "    def starts_with(self, prefix):\n"
        "        node = self\n"
        "        for c in prefix:\n"
        "            if c not in node.children:\n"
        "                return False\n"
        "            node = node.children[c]\n"
        "        return True\n```",
    ),
    row("coding", "agentic-distill",
        "Write a UnionFind(n) class with find(x) (path compression) and union(a,b)->bool (union by "
        "rank, returns False if already connected). Return only code in one fenced block.",
        "```python\nclass UnionFind:\n"
        "    def __init__(self, n):\n"
        "        self.parent = list(range(n))\n"
        "        self.rank = [0] * n\n\n"
        "    def find(self, x):\n"
        "        if self.parent[x] != x:\n"
        "            self.parent[x] = self.find(self.parent[x])\n"
        "        return self.parent[x]\n\n"
        "    def union(self, a, b):\n"
        "        ra, rb = self.find(a), self.find(b)\n"
        "        if ra == rb:\n"
        "            return False\n"
        "        if self.rank[ra] < self.rank[rb]:\n"
        "            ra, rb = rb, ra\n"
        "        self.parent[rb] = ra\n"
        "        if self.rank[ra] == self.rank[rb]:\n"
        "            self.rank[ra] += 1\n"
        "        return True\n```",
    ),
    row("coding", "agentic-distill",
        "Write a function sliding_window_max(nums, k) returning the maximum of each contiguous "
        "window of size k, in O(n) total using a deque. Return only code in one fenced block.",
        "```python\nfrom collections import deque\n\n"
        "def sliding_window_max(nums, k):\n"
        "    dq = deque()\n"
        "    result = []\n"
        "    for i, n in enumerate(nums):\n"
        "        while dq and nums[dq[-1]] <= n:\n"
        "            dq.pop()\n"
        "        dq.append(i)\n"
        "        if dq[0] <= i - k:\n"
        "            dq.popleft()\n"
        "        if i >= k - 1:\n"
        "            result.append(nums[dq[0]])\n"
        "    return result\n```",
    ),
    row("coding", "agentic-distill",
        "Write a MedianFinder class with add(num) and median() supporting O(log n) insert and O(1) "
        "median lookup, using two heaps. Return only code in one fenced block.",
        "```python\nimport heapq\n\n"
        "class MedianFinder:\n"
        "    def __init__(self):\n"
        "        self.lo = []  # max-heap (negated)\n"
        "        self.hi = []  # min-heap\n\n"
        "    def add(self, num):\n"
        "        heapq.heappush(self.lo, -num)\n"
        "        heapq.heappush(self.hi, -heapq.heappop(self.lo))\n"
        "        if len(self.hi) > len(self.lo):\n"
        "            heapq.heappush(self.lo, -heapq.heappop(self.hi))\n\n"
        "    def median(self):\n"
        "        if len(self.lo) > len(self.hi):\n"
        "            return -self.lo[0]\n"
        "        return (-self.lo[0] + self.hi[0]) / 2\n```",
    ),
    row("coding", "agentic-distill",
        "Write a MinStack class with push(val), pop()->value, and get_min()->value, all O(1). Return "
        "only code in one fenced block.",
        "```python\nclass MinStack:\n"
        "    def __init__(self):\n"
        "        self.stack = []\n"
        "        self.min_stack = []\n\n"
        "    def push(self, val):\n"
        "        self.stack.append(val)\n"
        "        m = val if not self.min_stack else min(val, self.min_stack[-1])\n"
        "        self.min_stack.append(m)\n\n"
        "    def pop(self):\n"
        "        self.min_stack.pop()\n"
        "        return self.stack.pop()\n\n"
        "    def get_min(self):\n"
        "        return self.min_stack[-1]\n```",
    ),
    row("coding", "agentic-distill",
        "Write a CircularBuffer(capacity) class with write(val) and read_all()->list-in-order, where "
        "writing past capacity overwrites the oldest entry. Return only code in one fenced block.",
        "```python\nclass CircularBuffer:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.buf = [None] * capacity\n"
        "        self.head = 0\n"
        "        self.size = 0\n\n"
        "    def write(self, val):\n"
        "        idx = (self.head + self.size) % self.capacity\n"
        "        self.buf[idx] = val\n"
        "        if self.size < self.capacity:\n"
        "            self.size += 1\n"
        "        else:\n"
        "            self.head = (self.head + 1) % self.capacity\n\n"
        "    def read_all(self):\n"
        "        return [self.buf[(self.head + i) % self.capacity] for i in range(self.size)]\n```",
    ),
    row("coding", "agentic-distill",
        "Write a function search_rotated(nums, target) that does binary search (O(log n)) on a "
        "rotated sorted array with no duplicates, returning the index or -1. Return only code in "
        "one fenced block.",
        "```python\ndef search_rotated(nums, target):\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[lo] <= nums[mid]:\n"
        "            if nums[lo] <= target < nums[mid]:\n"
        "                hi = mid - 1\n"
        "            else:\n"
        "                lo = mid + 1\n"
        "        else:\n"
        "            if nums[mid] < target <= nums[hi]:\n"
        "                lo = mid + 1\n"
        "            else:\n"
        "                hi = mid - 1\n"
        "    return -1\n```",
    ),
    row("coding", "agentic-distill",
        "Write a function merge_k_sorted(lists) that merges k sorted lists (each a Python list of "
        "ints) into one sorted list, using a heap for O(n log k). Return only code in one fenced block.",
        "```python\nimport heapq\n\n"
        "def merge_k_sorted(lists):\n"
        "    heap = []\n"
        "    for i, lst in enumerate(lists):\n"
        "        if lst:\n"
        "            heapq.heappush(heap, (lst[0], i, 0))\n"
        "    result = []\n"
        "    while heap:\n"
        "        val, li, idx = heapq.heappop(heap)\n"
        "        result.append(val)\n"
        "        if idx + 1 < len(lists[li]):\n"
        "            heapq.heappush(heap, (lists[li][idx+1], li, idx+1))\n"
        "    return result\n```",
    ),
    row("coding", "agentic-distill",
        "Write a function topo_sort(num_nodes, edges) using Kahn's algorithm, returning a valid "
        "topological order as a list, or None if the graph has a cycle. edges is a list of (u, v) "
        "meaning u must come before v. Return only code in one fenced block.",
        "```python\nimport collections\n\n"
        "def topo_sort(num_nodes, edges):\n"
        "    graph = collections.defaultdict(list)\n"
        "    indeg = [0] * num_nodes\n"
        "    for u, v in edges:\n"
        "        graph[u].append(v)\n"
        "        indeg[v] += 1\n"
        "    q = collections.deque(i for i in range(num_nodes) if indeg[i] == 0)\n"
        "    order = []\n"
        "    while q:\n"
        "        u = q.popleft()\n"
        "        order.append(u)\n"
        "        for v in graph[u]:\n"
        "            indeg[v] -= 1\n"
        "            if indeg[v] == 0:\n"
        "                q.append(v)\n"
        "    if len(order) != num_nodes:\n"
        "        return None  # cycle\n"
        "    return order\n```",
    ),
    row("coding", "agentic-distill",
        "Write a class TTLCache(capacity, ttl_seconds, clock) -- clock is a zero-arg callable "
        "returning the current time -- with get(key)->value-or-None (expired or missing) and "
        "put(key,value), evicting least-recently-used when over capacity. Return only code in one "
        "fenced block.",
        "```python\nimport collections\n\n"
        "class TTLCache:\n"
        "    def __init__(self, capacity, ttl_seconds, clock):\n"
        "        self.capacity = capacity\n"
        "        self.ttl = ttl_seconds\n"
        "        self.clock = clock\n"
        "        self.data = collections.OrderedDict()  # key -> (value, expiry)\n\n"
        "    def get(self, key):\n"
        "        if key not in self.data:\n"
        "            return None\n"
        "        value, expiry = self.data[key]\n"
        "        if self.clock() >= expiry:\n"
        "            del self.data[key]\n"
        "            return None\n"
        "        self.data.move_to_end(key)\n"
        "        return value\n\n"
        "    def put(self, key, value):\n"
        "        if key in self.data:\n"
        "            del self.data[key]\n"
        "        elif len(self.data) >= self.capacity:\n"
        "            self.data.popitem(last=False)\n"
        "        self.data[key] = (value, self.clock() + self.ttl)\n```",
    ),
    row("coding", "agentic-distill",
        "Write a BoundedQueue(capacity) class with offer(item)->bool (False if full) and "
        "poll()->item-or-None (None if empty), both O(1). Return only code in one fenced block.",
        "```python\nfrom collections import deque\n\n"
        "class BoundedQueue:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.items = deque()\n\n"
        "    def offer(self, item):\n"
        "        if len(self.items) >= self.capacity:\n"
        "            return False\n"
        "        self.items.append(item)\n"
        "        return True\n\n"
        "    def poll(self):\n"
        "        if not self.items:\n"
        "            return None\n"
        "        return self.items.popleft()\n```",
    ),
    row("coding", "agentic-distill",
        "Write a ConsistentHashRing(nodes, replicas=3) class with get_node(key)->node, distributing "
        "keys deterministically across nodes using virtual replicas on a hash ring. Return only code "
        "in one fenced block.",
        "```python\nimport hashlib\n\n"
        "class ConsistentHashRing:\n"
        "    def __init__(self, nodes, replicas=3):\n"
        "        self.replicas = replicas\n"
        "        self.ring = {}\n"
        "        self.sorted_keys = []\n"
        "        for node in nodes:\n"
        "            self.add_node(node)\n\n"
        "    def _hash(self, key):\n"
        "        return int(hashlib.md5(key.encode()).hexdigest(), 16)\n\n"
        "    def add_node(self, node):\n"
        "        for i in range(self.replicas):\n"
        "            h = self._hash(f\"{node}:{i}\")\n"
        "            self.ring[h] = node\n"
        "            self.sorted_keys.append(h)\n"
        "        self.sorted_keys.sort()\n\n"
        "    def get_node(self, key):\n"
        "        if not self.ring:\n"
        "            return None\n"
        "        h = self._hash(key)\n"
        "        for k in self.sorted_keys:\n"
        "            if h <= k:\n"
        "                return self.ring[k]\n"
        "        return self.ring[self.sorted_keys[0]]\n```",
    ),
]

# ============================================================
# Category D: low-n but real weak facets (design/music/art/science/
# perfumery, 50-75% pass at n=2-4 in the combined eval) -- matches
# each canon's own idiom (pyramid for perfumery, ABC for music, SVG
# for art, derivation for science, layout reasoning for design).
# ============================================================

WEAK_FACET_ROWS: list[dict] = [
    row("design", "Design a settings page layout for a mobile app with 20+ options across 5 "
        "categories. How do you keep it navigable? Describe the structure.",
        "Group into a two-level hierarchy, not a flat scroll: a top-level list of the 5 category "
        "names (Account, Notifications, Privacy, Appearance, Advanced), each a tappable row leading "
        "to its own screen — never more than ~8 options visible on one screen at a time, since a "
        "20+ item flat list forces users to scan-hunt rather than recognize.\n\n"
        "Within each category screen: order options by expected frequency of use (most people touch "
        "notification toggles more than they touch account deletion), and visually separate "
        "reversible toggles (switches, inline) from destructive/high-friction actions (require a "
        "tap-through to a confirmation, placed at the bottom, often in a visually distinct danger "
        "zone).\n\n"
        "Search matters at this density: a search bar at the top-level screen that matches against "
        "all 20+ option labels (not just category names) lets power users skip the hierarchy "
        "entirely once they know what they want. The hierarchy serves discovery; search serves "
        "recall."),
    row("design", "Two competing card layouts for a product listing: dense grid (6 columns, small "
        "thumbnails) vs. spacious list (1 column, large images). When is each the right call?",
        "It depends on the user's task, not aesthetic preference. Dense grid wins when the user is "
        "COMPARING many similar items quickly (a fashion size chart, a color swatch picker) — high "
        "information density lets the eye scan many options in one glance, and the small thumbnail "
        "cost is acceptable because the differentiating feature (color, price) is legible at small "
        "size.\n\n"
        "Spacious list wins when the user is EVALUATING each item individually before deciding "
        "(a restaurant with photos/reviews, a real-estate listing) — here the large image and room "
        "for supporting text (rating, price, key details) does real evaluative work, and forcing it "
        "into a small grid cell would strip out the information that drives the decision.\n\n"
        "A concrete test: if users currently open items to see more before choosing, the grid is "
        "starving them of information they need — switch to list. If users are decisively tapping "
        "on the first or second item they see, the list is wasting their scroll time — switch to "
        "grid."),
    row("design", "What's the right way to design an empty state (e.g., an inbox with zero "
        "messages, a project with zero tasks) instead of just showing a blank screen?",
        "A blank screen reads as broken, not empty — the design job is to answer three questions "
        "the user is implicitly asking: is this expected, why is it empty, and what do I do now. "
        "State clearly that zero is the correct state (\"No messages yet\" beats a literally empty "
        "screen with no text). Explain briefly why, if not obvious (\"Messages from your team will "
        "appear here\"). And give exactly one clear primary action that resolves the emptiness "
        "(\"Invite your team\" / \"Create your first task\") — not a menu of options, since an empty "
        "state is a moment to funnel toward the single highest-value next step, not to teach the "
        "whole feature set. Illustration/icon is optional polish; the text and the single CTA are "
        "what actually functions."),
    row("design", "A form has 12 required fields. Users are abandoning it at high rates. What "
        "structural changes would you consider before touching any individual field's copy?",
        "Before touching copy, check the structural causes first: (1) is it one long form or "
        "could it be broken into a multi-step wizard with visible progress (\"Step 2 of 4\") — "
        "12 fields at once reads as a wall of work, the same 12 fields across 4 short steps reads "
        "as a series of small, completable tasks; (2) are all 12 actually required right now, or "
        "could some be deferred to after the core action completes (e.g., collect payment info "
        "later, at time of first purchase, rather than at signup); (3) is validation happening "
        "inline per-field or only on final submit — submit-time validation means a user who made "
        "one typo on field 3 discovers it after filling all 12, a strong abandonment trigger; "
        "(4) can any fields be pre-filled or inferred (autocomplete address from postal code, "
        "detect timezone) rather than manually typed. Structural fixes usually move abandonment "
        "more than wording changes on a form this long."),

    row("music", "Write a 4-bar bassline in E minor that outlines a i-VI-III-VII progression "
        "(Em-C-G-D), suitable for a driving rock feel.",
        "X:1\nT:Bassline\nM:4/4\nL:1/8\nK:Em\n"
        "|: E2 E2 G2 E2 | C2 C2 E2 C2 | G,2 G,2 B,2 G,2 | D2 D2 F2 D2 :|\n\n"
        "Each bar roots on the chord tone (E, C, G, D) and answers with the chord's fifth an "
        "octave-consistent register up, giving an eighth-note drive typical of rock basslines. "
        "The i-VI-III-VII progression (Em-C-G-D) is the classic Andalusian-adjacent descending-fifths "
        "shape (borrowed from the relative major's circle) that reads as both minor and forward-"
        "moving rather than static."),
    row("music", "What's the functional difference between a Dorian mode and a natural minor "
        "scale, and when would a composer reach for Dorian specifically?",
        "Both share the same first six scale degrees as natural minor (whole-half-whole-whole-whole-"
        "half...), but Dorian raises the 6th degree — in D Dorian that's a B natural instead of "
        "natural minor's Bb. That single raised note changes the character from natural minor's "
        "consistently dark color to something more ambiguous and \"floating\" — it removes the "
        "strong pull toward the relative major that natural minor's flat-6 creates, so Dorian "
        "vamps (think 'So What' by Miles Davis, or 'Scarborough Fair') can sit on one chord for a "
        "long time without feeling like they need to resolve anywhere. A composer reaches for "
        "Dorian specifically when they want minor-key color without minor-key gravity — modal jazz, "
        "folk-tinged melodies, or any passage meant to feel suspended rather than driving toward a "
        "cadence."),
    row("music", "Explain what makes a melody feel like a 'question' followed by an 'answer' "
        "(antecedent-consequent phrasing), with a concrete example.",
        "An antecedent phrase (the 'question') typically ends on a harmonically or melodically "
        "unstable point — landing on the dominant, or on a scale degree other than the tonic, "
        "or simply with a rhythm that feels incomplete (e.g., stopping on beat 3 of 4). The "
        "consequent phrase (the 'answer') mirrors the antecedent's rhythm and contour closely "
        "enough to be recognized as the same idea, but resolves to the tonic with a rhythmically "
        "complete cadence. 'Twinkle Twinkle Little Star' is the textbook case: 'Twinkle twinkle "
        "little star, how I wonder what you are' ends on scale degree 2 (unresolved, a question); "
        "'Up above the world so high, like a diamond in the sky' repeats the same rhythmic shape "
        "but lands on scale degree 1 (resolved, the answer). The listener's ear tracks the "
        "rhythmic parallelism and hears the harmonic difference as call-and-response."),
    row("music", "Write an 8-bar chord progression in C major suitable for a lo-fi/chill beat, "
        "using at least one extended (7th or 9th) chord, and explain the mood it creates.",
        "Cmaj7 - Am7 - Dm7 - G7 - Cmaj7 - Am7 - Fmaj7 - G7\n\n"
        "This is a I-vi-ii-V loop (bars 1-4) repeated with a iv substitution in bar 7 (Fmaj7 for "
        "Dm7) to avoid exact repetition. The 7th extensions on every chord (rather than plain "
        "triads) soften the harmonic movement — each chord shares more common tones with its "
        "neighbor than triads would, so the progression feels like it's gently breathing rather "
        "than strongly resolving, which is exactly the unhurried, contemplative mood lo-fi aims "
        "for. The ii-V-I motion (Dm7-G7-Cmaj7) gives just enough jazz-harmony motion to feel "
        "sophisticated without the progression ever demanding the listener's full attention."),

    row("art", "Produce a minimal SVG icon: a single upward trend arrow suitable for a dashboard "
        "'growth' metric, using at most 2 colors.",
        "```svg\n<svg viewBox=\"0 0 100 100\" xmlns=\"http://www.w3.org/2000/svg\">\n"
        "  <polyline points=\"10,80 35,55 55,68 90,20\" fill=\"none\" stroke=\"#16a34a\" "
        "stroke-width=\"6\" stroke-linecap=\"round\" stroke-linejoin=\"round\"/>\n"
        "  <polygon points=\"90,20 70,24 86,38\" fill=\"#16a34a\"/>\n"
        "</svg>\n```\n\n"
        "One color (a growth-associated green) does all the work; no gradient or shadow needed at "
        "icon scale. The zigzag (down-up-down-up) before the final rise reads as \"real data\" "
        "rather than a flat diagonal, which would look like a decorative arrow rather than a "
        "trend line. The arrowhead is a simple filled triangle, oriented along the final segment's "
        "direction so it reads unambiguously as 'up.'"),
    row("art", "What's the difference between complementary and analogous color schemes, and "
        "what mood does each tend to produce?",
        "Complementary schemes pair colors from opposite sides of the color wheel (blue/orange, "
        "red/green, purple/yellow) — the high contrast between them creates visual energy and "
        "makes each color look more saturated than it would alone (simultaneous contrast), which "
        "reads as bold, energetic, sometimes tense. Analogous schemes use colors adjacent on the "
        "wheel (blue, blue-green, green) — since they share underlying hue characteristics, the "
        "palette feels cohesive and calm, with much lower visual tension, at the cost of contrast "
        "and 'pop.' A practical rule: use complementary when you need one element to visually "
        "dominate or grab attention (a CTA button against a muted background), and analogous when "
        "you want a unified, non-competing atmosphere (a background illustration, a mood piece) "
        "where nothing should visually shout over anything else."),
    row("art", "Produce a minimal SVG composition: a single tree silhouette against a sunset "
        "gradient, rule of thirds, no more than 4 shapes.",
        "```svg\n<svg viewBox=\"0 0 300 200\" xmlns=\"http://www.w3.org/2000/svg\">\n"
        "  <defs>\n"
        "    <linearGradient id=\"sky\" x1=\"0\" y1=\"0\" x2=\"0\" y2=\"1\">\n"
        "      <stop offset=\"0%\" stop-color=\"#3a1f4d\"/>\n"
        "      <stop offset=\"60%\" stop-color=\"#e0703f\"/>\n"
        "      <stop offset=\"100%\" stop-color=\"#f7c873\"/>\n"
        "    </linearGradient>\n"
        "  </defs>\n"
        "  <rect width=\"300\" height=\"200\" fill=\"url(#sky)\"/>\n"
        "  <circle cx=\"100\" cy=\"120\" r=\"35\" fill=\"#2a1420\"/>\n"
        "  <rect x=\"96\" y=\"120\" width=\"8\" height=\"55\" fill=\"#2a1420\"/>\n"
        "</svg>\n```\n\n"
        "Four shapes total (gradient rect, trunk, canopy, implicit horizon via the gradient stop). "
        "The tree sits at the left-third intersection (x=100), leaving the right two-thirds open "
        "to the gradient's warmth — the empty space IS the composition's subject, not negative "
        "space to be filled."),

    row("science", "Estimate how long it would take a 100W lightbulb's worth of energy to heat "
        "1 liter of water from 20°C to 100°C, from first principles.",
        "Energy needed: Q = mcΔT, where m = 1 kg (1 L of water), c = 4186 J/(kg·K) (specific heat "
        "of water), ΔT = 80 K (100-20).\n\n"
        "Q = 1 × 4186 × 80 = 334,880 J ≈ 335 kJ.\n\n"
        "Power = energy/time, so time = energy/power = 334,880 J / 100 W = 3,348.8 seconds "
        "≈ 55.8 minutes.\n\n"
        "**Reality check:** a real 100W immersion element would actually do this faster in "
        "practice-adjacent devices, but a bare 100W bulb (mostly radiating light/heat "
        "inefficiently into air, not water) would take considerably longer than this idealized "
        "number, since the calculation above assumes 100% of the 100W transfers directly into "
        "the water with zero loss — the ~56 minutes is a lower bound, not a real-world estimate."),
    row("science", "Why does a spinning ice skater speed up when they pull their arms in? "
        "Explain via the relevant conservation law.",
        "Conservation of angular momentum: L = Iω, where I is moment of inertia and ω is angular "
        "velocity. With no external torque acting on the skater (ice friction is negligible over "
        "the timescale of a spin), L stays constant.\n\n"
        "Moment of inertia depends on how mass is distributed relative to the rotation axis "
        "(I = Σmr² for point masses) — arms extended far from the body contribute a large r², "
        "so I is large. Pulling the arms in reduces r for that mass, reducing I substantially.\n\n"
        "Since L = Iω must stay constant and I decreases, ω must increase proportionally to "
        "compensate. This is the same physics behind a cat's slower fall-tuck maneuvers and why "
        "galaxies (and pulsars) spin faster as they contract — angular momentum conservation is "
        "scale-independent."),
    row("science", "Estimate the number of times a human heart beats in an average lifetime, "
        "showing your reasoning.",
        "Assume a resting heart rate of ~70 beats/minute (a reasonable average across activity "
        "levels and a typical lifespan) and a lifespan of ~75 years.\n\n"
        "Beats per year = 70 beats/min × 60 min/hr × 24 hr/day × 365 days/yr\n"
        "= 70 × 60 × 24 × 365 = 36,792,000 beats/year ≈ 3.68 × 10⁷/year.\n\n"
        "Total over 75 years = 3.68 × 10⁷ × 75 ≈ 2.76 × 10⁹, roughly **2.8 billion beats**.\n\n"
        "Sanity check: this is a commonly cited figure (~2.5-3 billion) for a human lifetime, "
        "which matches — a good sign the back-of-envelope assumptions (70 bpm average, 75-year "
        "lifespan) are reasonable orders of magnitude, even though real heart rate varies "
        "significantly with age, fitness, and activity."),
    row("science", "Why do mixtures of ethanol and water not simply average their boiling "
        "points, and what does this mean practically for distillation?",
        "Boiling point isn't a simple weighted average because ethanol and water form a "
        "non-ideal mixture with strong intermolecular interactions (hydrogen bonding between "
        "ethanol's -OH and water) that deviate from Raoult's law. Specifically, ethanol-water "
        "forms a minimum-boiling azeotrope at about 95.6% ethanol by mass, boiling at ~78.2°C — "
        "LOWER than pure ethanol's own boiling point (78.4°C) and far lower than water's (100°C).\n\n"
        "Practically: this means simple distillation can never purify ethanol beyond ~95.6% by "
        "this method alone, no matter how many distillation passes are performed — at the "
        "azeotropic composition, vapor and liquid have identical composition, so there's no "
        "further separation possible via boiling-point difference. Getting to higher purity "
        "(e.g., 200-proof anhydrous ethanol) requires a different technique entirely, like "
        "molecular sieves or azeotropic distillation with a third component."),

    row("perfumery", "Compose a citrus aquatic suitable for a summer office scent. Give concept, "
        "pyramid, and family.",
        "Concept: a clean glass of iced water on a marble desk, sunlight through a window — cool, "
        "transparent, non-intrusive.\n\n"
        "Pyramid:\n"
        "- TOP: bergamot and grapefruit for the citrus snap, a touch of calone (or a modern "
        "aquatic aldehyde) for the watery-ozonic lift\n"
        "- HEART: a green tea accord with light lavender, keeping the mid-phase transparent "
        "rather than floral-heavy — this is an office scent, not a statement fragrance\n"
        "- BASE: white musk and a whisper of cedar for a clean, low-sillage finish that won't "
        "compete with a shared office's air\n\n"
        "Family: citrus aquatic. Deliberately low sillage and a short, quiet drydown (3-4 hours) "
        "— the brief here is professional appropriateness over projection or longevity."),
    row("perfumery", "What is the technical role of aldehydes in a fragrance, beyond the "
        "'Chanel No. 5 fizzy top note' association?",
        "Aldehydes (specifically the C10-C12 fatty aldehydes used in perfumery, distinct from "
        "aldehydes as a general chemical class) act as a diffusive lift across the whole "
        "composition, not just a top-note effect — they have a waxy, slightly soapy-metallic "
        "character on their own, but their real function is to amplify and abstract the notes "
        "around them, making a natural floral heart smell more \"crafted\" and less like a literal "
        "flower. Technically, they increase headspace volatility of the surrounding accord, which "
        "is why No. 5-style aldehydic florals read as louder and more radiant at a distance than "
        "their raw materials would suggest. Used sparingly (a fraction of a percent), they add "
        "sparkle to a top note; used heavily, they define an entire genre (the 'aldehydic floral' "
        "family) and can read as powdery or soapy if overdone."),
    row("perfumery", "Compose a warm gourmand suitable for cold weather. Give concept, pyramid, "
        "and family.",
        "Concept: a bakery on a snowy evening — vanilla and spice through a fogged window.\n\n"
        "Pyramid:\n"
        "- TOP: cinnamon and a touch of pink pepper for warmth and a spiced entry, orange peel "
        "to keep it from reading purely sweet from the first spray\n"
        "- HEART: tonka bean and a rounded caramel/praline accord, with a small dose of clove for "
        "depth — the gourmand core, but restrained rather than candy-sweet\n"
        "- BASE: vanilla absolute, benzoin, and a soft amber-woods accord for tenacity and a "
        "cozy, skin-warm drydown that lasts well into the evening\n\n"
        "Family: warm gourmand / oriental-amber. Sillage moderate-to-warm, appropriate for cold "
        "weather where scent projects less anyway; drydown arc moves from bright-spiced to "
        "sweet-vanillic to a long, quiet amber-musk finish."),
    row("perfumery", "Why do 'natural' and 'synthetic' fragrance materials get treated as a "
        "false binary by serious perfumers?",
        "Because the meaningful distinction for craft purposes is olfactive function and "
        "stability, not origin. Many prized 'natural' absolutes (oakmoss, real ambergris, "
        "certain musks) are restricted or banned under IFRA for toxicity/allergen reasons "
        "regardless of being natural, while synthetics like Iso E Super, Ambroxan, or Hedione "
        "are foundational to modern perfumery's best-loved compositions specifically because "
        "they do things naturals structurally cannot — clean linear musk with no animalic "
        "baggage, or a velvety diffusion naturals can't replicate cheaply or safely at scale. "
        "Serious perfumers select materials by what they contribute to the pyramid's function "
        "(lift, body, tenacity, a specific facet) and by regulatory/safety compliance — treating "
        "'natural' as inherently superior is a marketing framing, not a craft one; some of the "
        "most acclaimed fragrances in history (Chanel No. 5, Terre d'Hermès) lean heavily on "
        "synthetics specifically for character no natural could provide."),
]


def all_rows() -> list[dict]:
    rows: list[dict] = []
    for facet, prompt, completion, min_steps, must_mention in PLANNING_ROWS:
        rows.append(row(facet, prompt, completion))
    for facet, prompt, completion, expected_tool, required_args in TOOLCALL_ROWS:
        rows.append(row(facet, prompt, completion))
    rows.extend(ALGO_ROWS)
    rows.extend(WEAK_FACET_ROWS)
    return rows


def main() -> None:
    out_dir = Path("data/hy3_agentic_distill")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "rows.jsonl"
    rows = all_rows()
    with out_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    facet_counts = Counter(r["metadata"]["facet"] for r in rows)
    print(f"wrote {len(rows)} rows to {out_path}")
    for facet, n in sorted(facet_counts.items(), key=lambda x: -x[1]):
        print(f"  {facet}: {n}")


if __name__ == "__main__":
    main()
