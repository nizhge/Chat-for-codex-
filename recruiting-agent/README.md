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

## Customer feedback driven engineering (independent GitHub path)

Do not confuse vacancy relevance labels with product satisfaction. The candidate UI should optionally ask about overall satisfaction, matching, usability, application drafts and reliability, after meaningful use and again after an actual release. Read the release identifier from GET /status. Submit POST /satisfaction with required fields {"release":"<current release>","area":"overall","rating":4} (1–5); server rejects stale releases, unknown categories, arbitrary text and candidate-supplied user IDs. An optional fixed reason code is also supported (see below). One latest answer per candidate/area/release; retries do not increase sample size. Set RECRUITING_RELEASE to an immutable deployed build identifier for each rollout; "development" is local only. Candidate deletion removes satisfaction records. No answers from older releases are carried into a new release.

GET /admin/satisfaction is private, admin-token-only. The report suppresses cells with fewer than ten respondents and measures share of ratings 4–5 against a provisional 80% target. This is a descriptive, self-selected cohort, not proof of representative satisfaction or causal improvement. The minimum sample and target are initial engineering defaults, not measured benchmarks. The report is not automatically exported or publicly anonymized; do not publish small-cohort data, raw text, names, job IDs, tokens or private logs. UI prompts and actual deployment are still pending.

### Independent coding queue

A separate GitHub Actions workflow, .github/workflows/recruiting-feedback-developer.yml, evaluates the owner-approved issue queue hourly and when the owner labels an issue. It does not rely on ChatGPT tasks. On a public repository, public comments/issue text are untrusted. For now a maintainer reviews private aggregates or feedback, creates a sanitized issue using the repository owner's account, adds the label recruiting-feedback-ready (create this label once), and describes measurable acceptance criteria, affected area and expected post-release metric. Keep raw feedback private. The dispatcher only considers open owner-authored labeled issues, takes the oldest and refuses to dispatch while an eligible issue has an assignee. It never closes issues, merges PRs or deploys. Remove/transition an assignment only after checking the coding session and associated PR; use recruiting-feedback-verified only after an explicit outcome decision. If users remain dissatisfied after release, continue with a linked next iteration; CI alone cannot mark customer satisfaction. Avoid duplicate assignments.

The workflow defaults to a read-only dry run. To enable real code writing, the owner must already have or explicitly authorize a compatible GitHub Copilot cloud agent plan, enable it for this repository, provision a dedicated user-to-server credential supported by GitHub's current issue-assignment API, store it as the repository Actions secret RECRUITING_COPILOT_TOKEN, and set repository variable RECRUITING_FEEDBACK_AGENT_ENABLED=true. No token or billing change is made here. Never paste credentials into a chat or issue. Review GitHub's current permissions requirements (https://docs.github.com/en/copilot/how-tos/use-copilot-agents/cloud-agent/use-cloud-agent-via-the-api). GitHub's ordinary workflow token alone is not a substitute for the user credential. Only trusted default-branch workflow code may use the secret; no pull-request trigger for this dispatcher. An assignment receipt confirms assignment, not that the agent has completed a PR. The independent workflow will not run on its schedule until it is merged into the default branch; GitHub Actions scheduling can be delayed or disabled.

The loop is: private feedback -> reviewed safe issue -> native GitHub coding agent -> draft PR and regression tests -> review/release (explicit human gates) -> new satisfaction cohort -> continue or verify. No live UI, production feedback feed, unattended public issue export, credentials, paid service, merge or production rollout is provided by this patch.

### Optional contextual questions for an authenticated client

Use GET /satisfaction/preferences to read the candidate's preference (default false). Offer an explicit opt-in to optional product questions and a persistent opt-out, using PUT /satisfaction/preferences with {"enabled":true} or false. No unsolicited messages are sent. After meaningful usage and only when the candidate is present, the UI may POST /satisfaction/prompt with exactly {"context":"recommendations_viewed"}, {"context":"product_used"}, or {"context":"draft_reviewed"}. These contexts are client-reported signals, not independently verified usage. The response is {"prompt":null} or a single question with release, area, localization key, English fallback, 1–5 range and skippable=true. Render locally; let the candidate skip or opt out. Submit a prompted answer through POST /satisfaction with the returned interaction_token, release, area and rating. The token is one-shot and scoped to the authenticated candidate and active release/area; a stale, consumed, opted-out or superseded interaction returns HTTP 409. Do not retry an uncertain callback automatically. A guarded low rating returns a new interaction_token for its optional reason; include it with the same release/area/rating and selected reason. A newer voluntary answer invalidates prior callbacks, even if its rating is the same. Opt-out invalidates all pending interactions without erasing earlier answers or cooldown reservations. Pause and profile deletion also invalidate pending interactions. Tokens are internal callback state, not analytics; never log or export them. Voluntary ratings without a token remain possible without opting into prompts; integrations must not fall back to that path after a guarded callback fails.

Reservations are atomic, persist across restarts, are limited to one per candidate per seven days even across releases, and at most one per area/release (including skipped questions). Already answered areas are not prompted; paused or opted-out profiles receive none. Retries do not create duplicate questions: a lost response can consume the reservation conservatively rather than prompt twice. This is at-most-once issuance, not proof of delivery, display or response. Deletion clears preferences and reservations. Do not use a GET, background poll, or automatic message to reserve a prompt. Only request at a relevant user interaction; recheck preference before displaying cached responses. The client must localize, render and honor consent; Telegram/Resumetto UI is not connected by this change. No raw text or identifying records are exported to GitHub.

### Private feedback-to-engineering triage

GET /admin/improvement-candidates (admin token only) converts the current release's thresholded satisfaction report into a ranked list of candidate engineering hypotheses, not automatically diagnosed defects. It excludes areas with fewer than ten respondents and areas meeting the provisional 80% positive-share target. Sort order is lowest positive share first, then larger respondent count and stable area name. Each candidate includes private aggregate evidence, a release-independent dedup_key for matching an existing open task, and a fixed issue_draft with a category-specific investigation/test requirement. The draft contains no individual feedback, release identifier, or measured counts. The complete response is private; never publish it or its private_evidence to GitHub. A maintainer must validate a concrete issue, check existing tasks/PRs using the dedup key, review the sanitized draft, and approve an issue before using the independent dispatcher. A repeated GET performs no writes and cannot create tasks or trigger coding; no automatic export is implemented.

An empty queue is not necessarily satisfaction: insufficient_evidence means at least one area is undersampled and no eligible below-target area exists; targets_met_in_reported_cohort means all five areas meet the configured threshold in the reported cohort only. A low score is a signal, not proof of a cause. Corrected ratings and deletion update the queue; a new release starts with no ratings. The targets remain provisional and self-selected; do not claim all customers are satisfied or verified hiring outcomes have improved. Review consented qualitative evidence privately where available; no raw user text is accepted or exported by this endpoint.

### Optional structured follow-up to a low rating

A voluntary POST /satisfaction with rating 1–3 may return a skippable follow_up with question, localization key, release, area, rating and a fixed list of reason_codes for that area. Render it only within the current rating interaction, once; do not send a second unsolicited message. For a prompted interaction use the returned new interaction_token with the same release/area/rating plus a selected "reason" code in a second POST /satisfaction. Direct voluntary answers without tokens remain an explicit correction path, not a safe asynchronous callback protocol. The optional reason is separate from the rating and never increases respondent counts. A same-rating retry without reason preserves a stored reason; explicit null clears it, and changing the rating clears the old reason unless a new valid reason is supplied. Ratings 4–5 cannot carry a dissatisfaction reason. No free text or cross-area codes are accepted. Skipping the follow-up leaves the rating valid; a client should dismiss it locally. This API does not itself deliver surveys or track rendering.

Each reason is counted at most once per candidate/area/release, only for current non-positive ratings. The private admin satisfaction report and private engineering candidate evidence include a reported_reasons list only for individual reason buckets with at least ten respondents. This is a minimum-cell suppression rule, not a formal anonymization guarantee; never publish the full report, counts, rare reasons, or individual records. The fixed public issue draft remains unchanged and a maintainer must review it. A reason signals a candidate-reported problem, not a diagnosed defect. Old releases are excluded and profile deletion removes stored reasons. No UI, real user interviews, or production deployment is provided here.

### Runnable candidate survey reference client

`survey_client.py` is a standard-library terminal UI and a synchronous reference adapter for a trusted candidate-facing client. It connects to a running recruiting service using an existing **candidate** token (prompted without echo, or supplied through RECRUITING_CANDIDATE_TOKEN). It does not request tokens for other accounts or expose admin routes. Run locally after a genuine user interaction with an existing profile:

~~~sh
cd recruiting-agent
python survey_client.py recommendations_viewed --lang ru
# other contexts: product_used, draft_reviewed
python survey_client.py opt-out
~~~

The default origin is loopback HTTP; remote origins must be HTTPS, with redirects disabled. The interface is Russian or English, asks permission explicitly, displays a 1–5 question only if the API reserves one, allows skip and opt-out at either step, and renders optional localized structured reasons after a low score. A rating remains saved when the reason is skipped. It does not send messages or collect arbitrary text. It does not automatically retry uncertain writes. The reference session consumes callbacks once and rechecks release and consent before each submission; stale local callbacks are rejected. This client-side check is not an atomic server-side consent gate: simultaneous external opt-out or another client changing a rating may race with a voluntary POST. Production multi-client callback binding and atomic server guards remain necessary. Do not expose tokens or reuse a session across candidate identities.

For a bot adapter, instantiate one SurveySession per authenticated in-person interaction, serialize callbacks and bind each generation to the exact candidate/session, call begin only after meaningful usage, then rate/reason or skip/consent(False). Do not treat the reference terminal as a deployed Telegram UI or a background job. No bot account, delivery or production connection is included. The synthetic HTTP integration tests exercise localized rendering, consent, skip, low-rating reason, duplicate/stale callbacks, release changes, external opt-out and isolation.
