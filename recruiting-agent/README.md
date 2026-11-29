# Autonomous Recruiting Agent (candidate-side MVP)

A separate, headless Python worker for the Chat On Steroids fork. It does not automate the ChatGPT browser or require a running desktop app. A host that remains online is required; Docker restarts the service after process failures. The upstream Electron application is unchanged.

## What works in this MVP

- Authorized HTTPS JSON vacancy feeds and authenticated manual ingestion, idempotent by source and source job ID. No scraping or applications are sent. Explicitly closed or stale (14 days) vacancies are omitted. When a source changes a vacancy's normalized payload, its previous recommendation is hidden immediately until the next matching cycle; historical feedback stays linked to the original snapshot.
- Candidate-specific roles, skills, work modes and locations; explainable matching, up to 30 recommendations, short application drafts grounded in the candidate's declared skills. Repeated PUT /profile requests with equivalent normalized preferences preserve the existing shortlist and model state, including after a restart. Actual preference changes and pause transitions still invalidate the shortlist until the next matching cycle.
- Every 5 minutes by default: ingest feeds, recalculate matches, collect existing explicit feedback, evaluate a bounded challenger, and publish the shortlist. Persistent SQLite state, versioned models, decision evidence, basic health monitoring and feed failure reports.
- Candidate feedback is binary relevance plus optional structured reasons and separately reported funnel events (applied, reply, interview, offer, rejected, withdrawn). A negative relevance rating hides the exact vacancy content for that candidate and profile revision immediately; the next cycle fills the shortlist with other eligible jobs. An updated vacancy or changed profile may make the job eligible again. A corrected positive rating on the original recommendation restores eligibility on the next cycle. The last accepted rating per job/profile revision remains the learning label. Outcomes do not change ranking yet. No cross-candidate model training.
- Stable job-level holdout: at least 15 training and 5 holdout labels, two training label classes, a Brier-loss improvement greater than .005 over baseline and incumbent. Otherwise keep current weights. Evidence counts and metrics appear in candidate status. This is a lightweight offline gate, not proof of real-world lift; no LLM self-modification or automatic code deployment.

## Run

Python 3.11+ locally:
~~~
cd recruiting-agent
python -m unittest -v test_agent
# Set RECRUITING_ADMIN_TOKEN and RECRUITING_USERS_JSON in your shell
python agent.py
~~~

For always-on deployment on a trusted host:
~~~
cd recruiting-agent
cp .env.example .env
# Edit .env: replace both tokens with independent secrets; configure permitted feeds
docker compose up -d --build
docker compose ps
~~~

Local service binds to loopback; Docker publishes only to 127.0.0.1. A feed must be an administrator-configured HTTPS URL returning a JSON array with the exact job shape below (max 2,000 jobs and 1 MiB; no redirects). Set RECRUITING_FEEDS_JSON to an object mapping source names to those URLs. Source connectors, licensing, actual vacancies, production infrastructure and Resumetto integration are not provisioned by this repository.

## API

All routes except GET /health require Authorization: Bearer TOKEN. Admin and candidate tokens are different and candidate identity is derived from its token, not request input. Example data is synthetic.

Admin:
- POST /jobs: {"source":"demo","jobs":[{"id":"001","title":"Product Manager","company":"Example","url":"https://example.org/jobs/001","skills":["python","sql"],"mode":"remote","location":"remote","active":true}]}
- GET /admin/status: last completed cycle and per-feed ingestion/error summaries.

Candidate:
- PUT /profile: {"roles":["product manager"],"skills":["python"],"locations":[],"mode":"remote","paused":false}
- GET /recommendations: latest shortlist, model version, evidence, editable draft and original job link. After submitting a profile, the next worker cycle populates results.
- POST /feedback: {"recommendation_id":"<ID from shortlist>","rating":1,"outcome":"interview"}; rating 0 or 1, optional reason wrong_role/wrong_location/wrong_skills/closed/other. Send either rating or outcome or both. With an outcome, optionally send `"outcome_at":1700000000` (UTC Unix seconds, positive integer, not in the future) for the actual event time as reported by the candidate. A later explicit date corrects/backfills the same job/stage; a retry without a date preserves it. Receipt timestamps are stored separately and are never assumed to be event dates. Existing clients need not change.
- GET /status: evidence, funnel counts and `interview_timing` for that candidate. The latter includes reported interviews, same-job pairs with known dates, missing dates, out-of-order pairs and median applied-to-interview seconds (null when no valid pair). It is based only on candidate-reported dates, marked `verified: false`, not employer-confirmed evidence. A job contributes at most one pair; multiple applications to the same source job are not distinguished.
- DELETE /profile: delete candidate profile, recommendations, feedback and learned state from the live database. Backup retention must be separately managed.
- PUT /profile with paused=true (preserve other fields) pauses recommendations.

Modes: any, remote, hybrid, onsite. Locations are normalized exact-match strings; remote vacancies bypass the location restriction. Matching uses candidate-declared role phrases and skills only, not sensitive demographic attributes. User-supplied feedback is structured data, not executable instructions.

## Product and deployment gates

The goal is verified time to first relevant interview and offer, not volume of applications. The MVP counts reported stages and describes paired candidate-reported application-to-interview times. This is a completed-pair median, not time from search start, a cohort survival estimate or proof that an application or interview occurred. Missing and inconsistent dates are excluded and counted explicitly; legacy receipt-only events are not backfilled with invented dates. The service does not connect inboxes or verify outcomes. Add consented outcome verification and time-to-event metrics, vacancy source adapters, a Resumetto authenticated UI, per-tenant secure token issuance, rate limiting, TLS, backup/deletion procedures, incident monitoring and a canary/rollback gate before serving external users. Do not publish real candidate data, credentials, resumes or messages to the public GitHub repository. Do not use this candidate-side score for employer-side automated hiring, rejection or eligibility decisions.

Future improvement loop: collect opt-in corrections and verified interview/offer outcomes; form hypotheses; run versioned evaluations with a fresh untouched test set, fairness/privacy checks and a limited canary; promote only with measured evidence and a rollback path. Code and permissions changes require reviewed PRs. Do not train on private feedback across tenants without a lawful, explicitly consented process.

A desktop agent can use the bundled project skill in .agents/skills/recruiting-agent/SKILL.md to interact with a locally authorized instance. No provider account bypass, automatic browser chat, or unattended application submission is implemented.
