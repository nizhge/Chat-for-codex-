"""Candidate-side recruiting service. Python 3.11+, standard library only."""
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from urllib.parse import parse_qs, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener, Request

MAX_BODY = 1_048_576
MAX_JSON_DEPTH = 32
MAX_JOBS = 2000
FRESH_SECONDS = 14 * 86400
SNAPSHOT_RETENTION_SECONDS = 90 * 86400
OUTCOME_ATTRIBUTION_SECONDS = 365 * 86400
APPLICATION_OBSERVATION_SECONDS = 30 * 86400
OUTCOMES = {"applied", "reply", "interview", "offer", "rejected", "withdrawn"}
REASONS = {"wrong_role", "wrong_location", "wrong_skills", "closed", "other"}
MODES = {"any", "remote", "hybrid", "onsite"}
SATISFACTION_AREAS = ("overall", "matching", "usability", "application_drafts", "reliability")
SATISFACTION_MIN_RESPONDENTS = 10
SATISFACTION_TARGET = 0.80
# Fixed codes only. No arbitrary user text or instructions enter the engineering queue.
SATISFACTION_REASONS = {
    "overall": ("not_enough_value", "missing_feature", "difficult_to_use", "other"),
    "matching": ("wrong_role", "wrong_location", "wrong_skills", "outdated_vacancies", "other"),
    "usability": ("confusing_navigation", "too_many_steps", "unclear_next_step", "other"),
    "application_drafts": ("generic_text", "inaccurate_content", "difficult_to_edit", "other"),
    "reliability": ("slow_response", "error", "lost_progress", "other"),
}
PROMPT_COOLDOWN = 7 * 86400
PROMPT_RECOVERY_SECONDS = 600
PROMPT_CONTEXTS = {"recommendations_viewed": "matching", "product_used": "overall",
                   "draft_reviewed": "application_drafts"}
PROMPT_QUESTIONS = {"matching": "How relevant were these recommendations?",
                    "overall": "How satisfied are you with the product?",
                    "application_drafts": "How useful was the application draft?"}
# Fixed hypotheses, not user-authored text or proven root causes.
IMPROVEMENT_HYPOTHESES = {
    "matching": ("Investigate recommendation relevance",
                 "Reproduce a specific mismatch with synthetic candidate/job fixtures; compare ranking and hard filters before and after."),
    "usability": ("Investigate candidate workflow friction",
                  "Identify a concrete blocked or confusing interaction; demonstrate the fix with a client or HTTP regression test."),
    "application_drafts": ("Investigate usefulness of application drafts",
                           "Reproduce a specific draft deficiency; test that the draft is grounded in declared skills and remains editable."),
    "reliability": ("Investigate service reliability",
                    "Reproduce a specific failure; test recovery, persistence and isolation without exposing candidate data."),
    "overall": ("Investigate overall candidate satisfaction",
                "Identify a concrete, independently reproducible product defect or gap before changing code; add a regression test."),
}
ID = re.compile(r"^[a-zA-Z0-9_.-]{1,100}$")


def dump(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(dump(value).encode()).hexdigest()


def source_payload_intact(raw, proof):
    """A matching-revision digest is local evidence, not source authentication."""
    if proof is None:
        return True
    if not isinstance(raw, str):
        return False
    try:
        return hashlib.sha256(raw.encode()).hexdigest() == proof
    except UnicodeError:
        return False


def stored_object(raw):
    try:
        value = json.loads(raw)
    except (ValueError, TypeError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def current_snapshot(raw, feature_json, job_id):
    """Decode the minimum stored evidence needed for the shortlist and rating."""
    snapshot = stored_object(raw)
    if snapshot is None or not isinstance(snapshot.get("job"), dict):
        return None
    job = snapshot["job"]
    if job.get("id") != job_id:
        return None

    def strings(value):
        return isinstance(value, list) and all(isinstance(v, str) for v in value)

    try:
        evidence = json.loads(feature_json)
    except (ValueError, TypeError, RecursionError):
        return None
    if (not strings(evidence) or not strings(job.get("skills")) or
            not strings(snapshot.get("matched_skills")) or
            not strings(snapshot.get("missing_or_unlisted_skills")) or
            not isinstance(snapshot.get("draft"), str) or
            snapshot.get("draft_requires_review") is not True):
        return None
    return snapshot, evidence


def stored_job(raw, job_id):
    """Validate stored matching inputs without renormalizing historical jobs."""
    j = stored_object(raw)
    required = {"id", "source", "title", "company", "url", "skills", "mode", "location", "active"}
    if j is None or not required <= j.keys() or j.keys() - required - {"remote_locations"}:
        return None
    def valid_text(value):
        if not isinstance(value, str) or not value.strip():
            return False
        try:
            value.encode("utf-8")
        except UnicodeError:
            return False
        return True
    def strings(value):
        return isinstance(value, list) and all(valid_text(v) for v in value)
    if (not all(valid_text(j[k]) for k in ("id", "source", "title", "company", "url", "mode", "location"))
            or j["id"] != job_id or not ID.fullmatch(j["source"])
            or not job_id.startswith(j["source"] + ":")
            or not ID.fullmatch(job_id[len(j["source"]) + 1:])
            or j["mode"] not in MODES or type(j["active"]) is not bool
            or not strings(j["skills"])):
        return None
    if "remote_locations" in j and (j["mode"] != "remote" or not strings(j["remote_locations"])
                                    or not j["remote_locations"]):
        return None
    return j


def unit_score(value):
    """Stored heuristic scores must be finite numeric values in [0, 1]."""
    return type(value) in (int, float) and 0 <= value <= 1


def stored_weights(raw, version):
    """Validate a persisted incumbent against the learner's bounds and version."""
    weights = stored_object(raw)
    if weights is None or any(type(v) not in (int, float) or not -.25 <= v <= .25
                              for v in weights.values()):
        return None
    try:
        return weights if digest(weights) == version else None
    except (UnicodeError, ValueError):
        return None


def learning_evidence(rows):
    """Keep only usable, correctly bound historical rating evidence."""
    valid, invalid = [], 0
    for row in rows:
        if (current_snapshot(row["snapshot"], row["features"], row["job"]) is None or
                not unit_score(row["base"]) or
                type(row["rating"]) is not int or row["rating"] not in (0, 1)):
            invalid += 1
            continue
        valid.append({k: row[k] for k in ("job", "rating", "features", "base")})
    return valid, invalid


def clean(value, limit=200):
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError("Invalid or missing text field")
    return " ".join(value.split())


def terms(value, limit=50):
    if not isinstance(value, list) or len(value) > limit:
        raise ValueError("Invalid list")
    return sorted({clean(x, 100).casefold() for x in value})


def flag(value):
    if type(value) is not bool:
        raise ValueError("Expected boolean")
    return value


def identifier(value):
    if not isinstance(value, str) or not ID.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def https_url(value):
    url = clean(value, 2000)
    p = urlsplit(url)
    if p.scheme != "https" or not p.hostname or p.username or p.password:
        raise ValueError("HTTPS URL required")
    return url


def profile(raw):
    if not isinstance(raw, dict):
        raise ValueError("Expected profile object")
    p = {"roles": terms(raw.get("roles", [])),
         "skills": terms(raw.get("skills", [])),
         "locations": terms(raw.get("locations", [])),
         "mode": raw.get("mode", "any"),
         "paused": flag(raw.get("paused", False))}
    # Case folding can expand Unicode (e.g. ß -> ss). Keep stored profiles
    # readable and resubmittable by the candidate preference contract.
    if any(len(term) > 100 for field in ("roles", "skills", "locations")
           for term in p[field]):
        raise ValueError("Normalized profile term exceeds 100 characters")
    if not p["roles"] or p["mode"] not in MODES:
        raise ValueError("Specify roles and a valid mode")
    return p


def revision(p):
    return digest({k: v for k, v in p.items() if k != "paused"})


def stored_profile(raw, rev):
    """Validate persisted preferences without repairing or reinterpreting them."""
    p = stored_object(raw)
    if p is None or set(p) != {"roles", "skills", "locations", "mode", "paused"}:
        return None
    try:
        return p if profile(p) == p and revision(p) == rev else None
    except (ValueError, TypeError, UnicodeError):
        return None


def job(raw, source):
    if not isinstance(raw, dict):
        raise ValueError("Expected job object")
    mode = raw.get("mode", "any")
    if mode not in MODES:
        raise ValueError("Invalid job mode")
    result = {"id": source + ":" + identifier(raw.get("id")),
              "source": source, "title": clean(raw.get("title")),
              "company": clean(raw.get("company")), "url": https_url(raw.get("url")),
              "skills": terms(raw.get("skills", [])), "mode": mode,
              "location": clean(raw.get("location", "unknown")).casefold(),
              "active": flag(raw.get("active", True))}
    # Only explicit source metadata restricts remote geography. Display location
    # alone may be the company's headquarters, not a work-location rule.
    if "remote_locations" in raw:
        allowed = terms(raw["remote_locations"])
        if mode != "remote" or not allowed:
            raise ValueError("remote_locations requires remote mode and a nonempty list")
        result["remote_locations"] = allowed
    return result


def role_phrase_text(value):
    # Only word-internal hyphen variants are equivalent to a space.
    # Keep slash, plus, dot and other meaningful punctuation intact.
    return re.sub(r"(?<=\w)\s*[-\u2010\u2011]\s*(?=\w)", " ", value)


# Explicit role phrases only: no bare or ambiguous acronym expansion (PM, BA, BI).
# Keep the candidate's declared phrase as the feature and explanation.
ROLE_ALIAS_GROUPS = (
    ("machine learning engineer", "ml engineer"),
    ("quality assurance engineer", "qa engineer"),
    ("business intelligence analyst", "bi analyst"),
)
ROLE_ALIASES = {role: tuple(other for other in group if other != role)
                for group in ROLE_ALIAS_GROUPS for role in group}


# A separate version lets refresh preserve snapshots made with the original
# alias set, even when a title already contained another recognized alias.
EXTENDED_ROLE_ALIAS_GROUPS = (
    ("user experience designer", "ux designer"),
    ("user interface designer", "ui designer"),
    ("natural language processing engineer", "nlp engineer"),
    ("search engine optimization specialist", "seo specialist"),
)
EXTENDED_ROLE_ALIASES = {role: tuple(other for other in group if other != role)
                         for group in EXTENDED_ROLE_ALIAS_GROUPS for role in group}


def matched_roles(p, j, *, normalize=True, aliases=True, extended_aliases=True, canonical=True, mark_boundaries=True):
    title = j["title"].casefold()
    normalized_title = role_phrase_text(title) if normalize else title
    canonical_title = role_phrase_text(unicodedata.normalize("NFC", title)) if normalize and canonical else None

    def contains(phrase, text):
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        if not (normalize and canonical and mark_boundaries):
            return re.search(pattern, text) is not None
        # Python's \w excludes combining marks. They are not word boundaries:
        # rejecting adjacent marks prevents partial matches in decomposed titles.
        for match in re.finditer(pattern, text):
            if ((match.start() and unicodedata.category(text[match.start() - 1]).startswith("M")) or
                    (match.end() < len(text) and unicodedata.category(text[match.end()]).startswith("M"))):
                continue
            return True
        return False

    def matches(role):
        if contains(role, title):
            return True
        if not normalize:
            return False
        phrase = role_phrase_text(role)
        candidates = ROLE_ALIASES.get(phrase, ())
        if extended_aliases:
            candidates += EXTENDED_ROLE_ALIASES.get(phrase, ())
        if contains(phrase, normalized_title) or (aliases and any(
                contains(other, normalized_title) for other in candidates)):
            return True
        # Canonical equivalence only; do not strip accents or expand compatibility characters.
        return canonical_title is not None and contains(
            role_phrase_text(unicodedata.normalize("NFC", role)), canonical_title)

    return [r for r in p["roles"] if matches(r)]


def location_keys(values):
    # Canonical equivalence only: no accent stripping, aliases or prefix matching.
    # Keep stored terms and snapshots unchanged.
    return {unicodedata.normalize("NFC", value) for value in values}


def matched_skills(p, j):
    # Match canonically equivalent terms, but retain source spellings so the
    # returned lists partition the original source-listed skill entries.
    keys = location_keys(p["skills"])
    return sorted(s for s in set(j["skills"]) if unicodedata.normalize("NFC", s) in keys)


def scoring_skills(matched):
    # One feature per canonical skill. Prefer the composed source spelling
    # when present; preserve the existing feature for singleton groups.
    groups = {}
    for skill in matched:
        key = unicodedata.normalize("NFC", skill)
        if key not in groups or skill == key:
            groups[key] = skill
    return sorted(groups.values())


def skill_scoring_counts(matched, listed):
    return len(location_keys(matched)), len(location_keys(listed))


def features(p, j):
    if p["mode"] != "any" and j["mode"] != p["mode"]:
        return None
    if p["locations"]:
        locations = location_keys(p["locations"])
        if j["mode"] == "remote":
            allowed = j.get("remote_locations")
            if allowed is not None and not locations.intersection(location_keys(allowed)):
                return None
        elif not locations.intersection(location_keys([j["location"]])):
            return None
    roles = matched_roles(p, j)
    matched = matched_skills(p, j)
    f = ["role:" + r for r in roles] + ["skill:" + s for s in scoring_skills(matched)]
    if not roles and not matched:
        return None
    matched_count, listed_count = skill_scoring_counts(matched, j["skills"])
    coverage = matched_count / max(1, listed_count)
    return f, min(.98, .25 + .4 * bool(roles) + .33 * coverage), matched


def score(base, f, weights):
    return max(.01, min(.99, base + weights.get("bias", 0) +
                        sum(weights.get(k, 0) for k in f) / max(1, len(f))))


def holdout(job_id):
    return int(hashlib.sha256(job_id.encode()).hexdigest()[:8], 16) % 4 == 0


def learn(rows, incumbent):
    """One fixed challenger, user-local explicit labels, stable job-level holdout."""
    train = [r for r in rows if not holdout(r["job"])]
    test = [r for r in rows if holdout(r["job"])]
    report = {"train": len(train), "holdout": len(test), "promoted": False}
    if len(train) < 15 or len(test) < 5 or len({r["rating"] for r in train}) < 2:
        return incumbent, report
    residuals = {}
    for r in train:
        residual = r["rating"] - r["base"]
        for k in ["bias"] + json.loads(r["features"]):
            residuals.setdefault(k, []).append(residual)
    candidate = {k: round(max(-.25, min(.25, sum(v) / (len(v) + 8))), 4)
                 for k, v in residuals.items()}
    def loss(w):
        return sum((score(r["base"], json.loads(r["features"]), w) - r["rating"]) ** 2
                   for r in test) / len(test)
    current_loss, challenger_loss, baseline_loss = loss(incumbent), loss(candidate), loss({})
    report.update({"incumbent_brier": current_loss, "challenger_brier": challenger_loss,
                   "baseline_brier": baseline_loss})
    if candidate != incumbent and challenger_loss + .005 < min(current_loss, baseline_loss):
        report["promoted"] = True
        return candidate, report
    return incumbent, report


SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles(user TEXT PRIMARY KEY, payload TEXT NOT NULL, rev TEXT NOT NULL);
-- Separate edit versions protect preferences without changing recommendation identity.
CREATE TABLE IF NOT EXISTS profile_edit_versions(user TEXT PRIMARY KEY, token TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS profile_edit_version_insert AFTER INSERT ON profiles BEGIN
  INSERT INTO profile_edit_versions VALUES(NEW.user,lower(hex(randomblob(32))))
  ON CONFLICT(user) DO UPDATE SET token=excluded.token;
END;
CREATE TRIGGER IF NOT EXISTS profile_edit_version_update AFTER UPDATE ON profiles
  WHEN OLD.payload<>NEW.payload OR OLD.rev<>NEW.rev BEGIN
  INSERT INTO profile_edit_versions VALUES(NEW.user,lower(hex(randomblob(32))))
  ON CONFLICT(user) DO UPDATE SET token=excluded.token;
END;
CREATE TRIGGER IF NOT EXISTS profile_edit_version_delete AFTER DELETE ON profiles BEGIN
  DELETE FROM profile_edit_versions WHERE user=OLD.user;
END;
INSERT OR IGNORE INTO profile_edit_versions SELECT user,lower(hex(randomblob(32))) FROM profiles;
-- A completed matching cycle is tied to the exact candidate profile edit version.
-- No backfill: a legacy empty shortlist is not proof of a completed evaluation.
CREATE TABLE IF NOT EXISTS matching_refresh_versions(user TEXT PRIMARY KEY, token TEXT NOT NULL);
-- Legacy profiles intentionally have no generation until deleted and recreated.
CREATE TABLE IF NOT EXISTS profile_generations(user TEXT PRIMARY KEY, token TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, payload TEXT NOT NULL, seen REAL NOT NULL);
CREATE TABLE IF NOT EXISTS job_source_revisions(id TEXT PRIMARY KEY, revision INTEGER NOT NULL);
-- Record only accepted normalized content; never backfill from possibly damaged jobs.
CREATE TABLE IF NOT EXISTS job_source_payload_digests(
  id TEXT PRIMARY KEY, revision INTEGER NOT NULL, digest TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS job_source_observations(id TEXT PRIMARY KEY, observed_at INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS models(user TEXT PRIMARY KEY, rev TEXT NOT NULL, weights TEXT NOT NULL,
  version TEXT NOT NULL, evidence TEXT NOT NULL, report TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS recommendations(id TEXT PRIMARY KEY, user TEXT NOT NULL, job TEXT NOT NULL,
  rev TEXT NOT NULL, features TEXT NOT NULL, base REAL NOT NULL, score REAL NOT NULL,
  version TEXT NOT NULL, snapshot TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS rec_user ON recommendations(user);
CREATE TABLE IF NOT EXISTS outcome_attribution(
  id TEXT PRIMARY KEY, user TEXT NOT NULL, job TEXT NOT NULL, selected REAL NOT NULL);
CREATE INDEX IF NOT EXISTS outcome_attribution_user ON outcome_attribution(user);
CREATE INDEX IF NOT EXISTS outcome_attribution_selected ON outcome_attribution(selected);
-- Old compact keys cannot distinguish a ranking selection from a pruned snapshot.
-- Keep explicit provenance separate so a rollback can still write four-column keys.
CREATE TABLE IF NOT EXISTS outcome_attribution_provenance(
  id TEXT PRIMARY KEY, basis TEXT NOT NULL CHECK(basis IN ('ranking_selection','snapshot_creation')));
CREATE TRIGGER IF NOT EXISTS outcome_attribution_provenance_update AFTER UPDATE ON outcome_attribution BEGIN
  DELETE FROM outcome_attribution_provenance WHERE id=OLD.id OR id=NEW.id;
END;
CREATE TRIGGER IF NOT EXISTS outcome_attribution_provenance_delete AFTER DELETE ON outcome_attribution BEGIN
  DELETE FROM outcome_attribution_provenance WHERE id=OLD.id;
END;
DELETE FROM outcome_attribution_provenance WHERE id NOT IN (SELECT id FROM outcome_attribution);
-- Archive only the display identity from a pruned snapshot, never live source
-- metadata, drafts, links or skills. The compact key owns its retention.
CREATE TABLE IF NOT EXISTS outcome_attribution_display(
  id TEXT PRIMARY KEY, user TEXT NOT NULL, job TEXT NOT NULL,
  title TEXT NOT NULL, company TEXT NOT NULL);
CREATE TRIGGER IF NOT EXISTS outcome_attribution_display_archive AFTER DELETE ON recommendations
  WHEN json_valid(OLD.snapshot) BEGIN
  INSERT OR IGNORE INTO outcome_attribution_display
    SELECT OLD.id,OLD.user,OLD.job,json_extract(OLD.snapshot,'$.job.title'),
           json_extract(OLD.snapshot,'$.job.company')
    WHERE json_type(OLD.snapshot,'$.job.title')='text'
      AND json_type(OLD.snapshot,'$.job.company')='text'
      AND EXISTS (SELECT 1 FROM outcome_attribution a
                  WHERE a.id=OLD.id AND a.user=OLD.user AND a.job=OLD.job);
END;
CREATE TRIGGER IF NOT EXISTS outcome_attribution_display_delete AFTER DELETE ON outcome_attribution BEGIN
  DELETE FROM outcome_attribution_display WHERE id=OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS outcome_attribution_display_rekey AFTER UPDATE ON outcome_attribution
  WHEN OLD.id<>NEW.id OR OLD.user<>NEW.user OR OLD.job<>NEW.job BEGIN
  DELETE FROM outcome_attribution_display WHERE id=OLD.id OR id=NEW.id;
END;
DELETE FROM outcome_attribution_display WHERE NOT EXISTS (
  SELECT 1 FROM outcome_attribution a WHERE a.id=outcome_attribution_display.id
    AND a.user=outcome_attribution_display.user AND a.job=outcome_attribution_display.job);
CREATE TABLE IF NOT EXISTS shortlist(user TEXT NOT NULL, position INTEGER NOT NULL, rec TEXT NOT NULL,
  PRIMARY KEY(user,position));
CREATE TABLE IF NOT EXISTS ratings(user TEXT NOT NULL, job TEXT NOT NULL, rev TEXT NOT NULL,
  rec TEXT NOT NULL, rating INTEGER NOT NULL CHECK(rating IN (0,1)), reason TEXT, created REAL NOT NULL,
  PRIMARY KEY(user,job,rev));
-- A separate revision token prevents an old undo from deleting a later rating.
CREATE TABLE IF NOT EXISTS rating_versions(user TEXT NOT NULL, job TEXT NOT NULL, rev TEXT NOT NULL,
  token TEXT NOT NULL, PRIMARY KEY(user,job,rev));
CREATE TRIGGER IF NOT EXISTS rating_version_insert AFTER INSERT ON ratings BEGIN
  INSERT INTO rating_versions VALUES(NEW.user,NEW.job,NEW.rev,lower(hex(randomblob(32))))
  ON CONFLICT(user,job,rev) DO UPDATE SET token=excluded.token;
END;
CREATE TRIGGER IF NOT EXISTS rating_version_update AFTER UPDATE ON ratings BEGIN
  INSERT INTO rating_versions VALUES(NEW.user,NEW.job,NEW.rev,lower(hex(randomblob(32))))
  ON CONFLICT(user,job,rev) DO UPDATE SET token=excluded.token;
END;
CREATE TRIGGER IF NOT EXISTS rating_version_delete AFTER DELETE ON ratings BEGIN
  DELETE FROM rating_versions WHERE user=OLD.user AND job=OLD.job AND rev=OLD.rev;
END;
INSERT OR IGNORE INTO rating_versions SELECT user,job,rev,lower(hex(randomblob(32))) FROM ratings;
CREATE TABLE IF NOT EXISTS outcomes(user TEXT NOT NULL, job TEXT NOT NULL, stage TEXT NOT NULL,
  created REAL NOT NULL, PRIMARY KEY(user,job,stage));
CREATE TABLE IF NOT EXISTS satisfaction(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL,
  rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), created REAL NOT NULL,
  PRIMARY KEY(user,release,area));
CREATE TABLE IF NOT EXISTS satisfaction_reasons(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL, reason TEXT NOT NULL,
  PRIMARY KEY(user,release,area));
CREATE TABLE IF NOT EXISTS satisfaction_preferences(
  user TEXT PRIMARY KEY, enabled INTEGER NOT NULL CHECK(enabled IN (0,1)));
CREATE TABLE IF NOT EXISTS satisfaction_prompts(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL, issued REAL NOT NULL,
  PRIMARY KEY(user,release,area));
CREATE TABLE IF NOT EXISTS satisfaction_prompt_requests(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL, request_id TEXT NOT NULL,
  PRIMARY KEY(user,release,area), UNIQUE(user,release,request_id));
CREATE TABLE IF NOT EXISTS satisfaction_interactions(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL,
  token TEXT NOT NULL, phase TEXT NOT NULL CHECK(phase IN ('rating','reason')),
  PRIMARY KEY(user,release,area));
CREATE TABLE IF NOT EXISTS satisfaction_receipts(
  user TEXT NOT NULL, release TEXT NOT NULL, area TEXT NOT NULL,
  phase TEXT NOT NULL CHECK(phase IN ('rating','reason')),
  token_hash TEXT NOT NULL, next_hash TEXT, created REAL NOT NULL,
  PRIMARY KEY(user,release,area,phase));
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS model_history(user TEXT NOT NULL, rev TEXT NOT NULL, version TEXT NOT NULL,
  weights TEXT NOT NULL, report TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS outcome_event_times(
  user TEXT NOT NULL, job TEXT NOT NULL, stage TEXT NOT NULL, event_at INTEGER NOT NULL,
  PRIMARY KEY(user,job,stage));
-- Keep event dates tied to the stage lifetime, including legacy writers.
-- Separate triggers also install on databases with existing version triggers.
CREATE TRIGGER IF NOT EXISTS outcome_event_time_stage_insert AFTER INSERT ON outcomes BEGIN
  DELETE FROM outcome_event_times WHERE user=NEW.user AND job=NEW.job AND stage=NEW.stage;
END;
CREATE TRIGGER IF NOT EXISTS outcome_event_time_stage_delete AFTER DELETE ON outcomes BEGIN
  DELETE FROM outcome_event_times WHERE user=OLD.user AND job=OLD.job AND stage=OLD.stage;
END;
-- Tokens survive clearing a date and rotate on legacy writes too.
CREATE TABLE IF NOT EXISTS outcome_date_versions(
  user TEXT NOT NULL, job TEXT NOT NULL, stage TEXT NOT NULL, token TEXT NOT NULL,
  PRIMARY KEY(user,job,stage));
CREATE TRIGGER IF NOT EXISTS outcome_date_version_stage_insert AFTER INSERT ON outcomes BEGIN
  INSERT INTO outcome_date_versions VALUES(NEW.user,NEW.job,NEW.stage,lower(hex(randomblob(32))))
  ON CONFLICT(user,job,stage) DO UPDATE SET token=excluded.token;
END;
CREATE TRIGGER IF NOT EXISTS outcome_date_version_stage_delete AFTER DELETE ON outcomes BEGIN
  DELETE FROM outcome_date_versions WHERE user=OLD.user AND job=OLD.job AND stage=OLD.stage;
END;
CREATE TRIGGER IF NOT EXISTS outcome_date_version_insert AFTER INSERT ON outcome_event_times BEGIN
  UPDATE outcome_date_versions SET token=lower(hex(randomblob(32)))
  WHERE user=NEW.user AND job=NEW.job AND stage=NEW.stage;
END;
CREATE TRIGGER IF NOT EXISTS outcome_date_version_update AFTER UPDATE ON outcome_event_times
  WHEN OLD.event_at<>NEW.event_at BEGIN
  UPDATE outcome_date_versions SET token=lower(hex(randomblob(32)))
  WHERE user=NEW.user AND job=NEW.job AND stage=NEW.stage;
END;
CREATE TRIGGER IF NOT EXISTS outcome_date_version_delete AFTER DELETE ON outcome_event_times BEGIN
  UPDATE outcome_date_versions SET token=lower(hex(randomblob(32)))
  WHERE user=OLD.user AND job=OLD.job AND stage=OLD.stage;
END;
INSERT OR IGNORE INTO outcome_date_versions
  SELECT user,job,stage,lower(hex(randomblob(32))) FROM outcomes;
"""


class StaleInteraction(Exception):
    """An optional survey callback no longer refers to the active interaction."""


class HistoryMetadataConflict(Exception):
    """The historical subject shown to the candidate has changed."""


class OutcomeDateConflict(Exception):
    """The candidate's previously displayed outcome date is no longer current."""


class OutcomeStageConflict(Exception):
    """The candidate has already reported this stage for the source job."""


class CurrentRatingConflict(Exception):
    """The displayed recommendation is no longer eligible for current feedback."""


class ProfileEditConflict(Exception):
    """The displayed preferences no longer describe the candidate's current profile."""


class SupersededAttempt(RuntimeError):
    """An automatic worker no longer owns the current attempt."""


class Store:
    def __init__(self, path, release="development"):
        self.path = str(path)
        self.release = identifier(release)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            # executescript implicitly commits the transaction opened by db().
            # Start a new transaction inside the script so DDL and backfill
            # either commit together or roll back together on startup failure.
            db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)

    @contextmanager
    def db(self, *, readonly=False):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA busy_timeout=20000")
            # Read-only routes need a consistent snapshot, not a reserved write lock.
            if readonly:
                db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN" if readonly else "BEGIN IMMEDIATE")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    def ingest(self, source, items):
        # Preserve the integer return contract for manual ingestion and callers.
        return self.ingest_report(source, items)["ingested"]

    def ingest_report(self, source, items, *, attempt_token=None):
        """Return counts only after the entire validated batch commits."""
        source = identifier(source)
        if not isinstance(items, list) or len(items) > MAX_JOBS:
            raise ValueError("Expected bounded jobs array")
        now = time.time()
        jobs = []
        for item in items:
            j = job(item, source)
            version = item.get("source_revision")
            if "source_revision" in item and (type(version) is not int or not 1 <= version <= 2**63-1):
                raise ValueError("source_revision must be a positive signed 64-bit integer")
            observed = item.get("source_observed_at")
            if "source_observed_at" in item and (type(observed) is not int or not 1 <= observed <= now):
                raise ValueError("source_observed_at must be positive Unix seconds no later than receipt")
            jobs.append((j, version, observed))
        if len({j["id"] for j, _, _ in jobs}) != len(jobs):
            raise ValueError("Duplicate source job ID")
        accepted = 0
        unchanged = 0
        with self.db() as db:
            # Fence delayed feed responses in the same transaction as writes.
            if attempt_token is not None:
                self._require_automatic_attempt(db, attempt_token)
            for j, version, observed in jobs:
                key, payload = j["id"], dump(j)
                current = db.execute("SELECT revision FROM job_source_revisions WHERE id=?", (key,)).fetchone()
                if current:
                    if version is None:
                        raise ValueError("source_revision required for previously versioned job")
                    if version < current["revision"]:
                        continue
                prior_observation = db.execute("SELECT observed_at FROM job_source_observations WHERE id=?", (key,)).fetchone()
                if prior_observation and (observed is None or observed < prior_observation["observed_at"]):
                    raise ValueError("source_observed_at required and must not decrease for timestamped job")
                old = db.execute("SELECT payload FROM jobs WHERE id=?", (key,)).fetchone()
                same_payload = old is not None and old["payload"] == payload
                payload_digest = hashlib.sha256(payload.encode()).hexdigest() if version is not None else None
                if current and version == current["revision"]:
                    # A matching independently stored digest permits repair of the
                    # local payload, not a change to the source's revision contract.
                    # Legacy/rollback writers lack evidence for their new revisions.
                    proof = db.execute(
                        "SELECT digest FROM job_source_payload_digests WHERE id=? AND revision=?",
                        (key, version)).fetchone()
                    if (proof is not None and proof["digest"] != payload_digest) or (proof is None and not same_payload):
                        raise ValueError("Conflicting payload for source_revision")
                unchanged += int(same_payload)
                db.execute("INSERT INTO jobs VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET "
                           "payload=excluded.payload,seen=max(jobs.seen,excluded.seen)", (key, payload, now))
                if version is not None:
                    db.execute("INSERT INTO job_source_revisions VALUES(?,?) ON CONFLICT(id) DO UPDATE SET "
                               "revision=excluded.revision", (key, version))
                    db.execute("INSERT INTO job_source_payload_digests VALUES(?,?,?) ON CONFLICT(id) DO UPDATE SET "
                               "revision=excluded.revision,digest=excluded.digest", (key, version, payload_digest))
                if observed is not None:
                    db.execute("INSERT INTO job_source_observations VALUES(?,?) ON CONFLICT(id) DO UPDATE SET "
                               "observed_at=excluded.observed_at", (key, observed))
                accepted += 1
        return {"received": len(jobs), "ingested": accepted,
                "ignored_stale": len(jobs) - accepted, "unchanged": unchanged,
                "new_or_changed": accepted - unchanged}

    @staticmethod
    def _profile_row(db, user):
        row = db.execute(
            "SELECT p.payload,p.rev,v.token FROM profiles p JOIN profile_edit_versions v "
            "ON v.user=p.user WHERE p.user=?", (user,)).fetchone()
        if row is None:
            raise LookupError("Profile not found")
        if not isinstance(row["token"], str) or not re.fullmatch(r"[0-9a-f]{64}", row["token"]):
            raise ProfileEditConflict()
        return row

    @staticmethod
    def _profile_snapshot(db, user):
        row = Store._profile_row(db, user)
        p = stored_profile(row["payload"], row["rev"])
        if p is None:
            raise ProfileEditConflict()
        return {"profile": p, "profile_version": row["token"]}

    def get_profile(self, user):
        with self.db(readonly=True) as db:
            return self._profile_snapshot(db, user)

    def get_profile_recovery(self, user):
        """Expose only a version for explicit replacement, never damaged preferences."""
        with self.db(readonly=True) as db:
            row = self._profile_row(db, user)
            if stored_profile(row["payload"], row["rev"]) is not None:
                raise ProfileEditConflict()
            return {"profile_integrity_degraded": True, "profile_version": row["token"]}

    def edit_profile(self, user, data, *, recovery=False):
        required = {"profile", "expected_profile_version"}
        if recovery:
            required.add("confirm_recovery")
        if (not isinstance(data, dict) or set(data) != required
                or (recovery and data["confirm_recovery"] is not True)
                or not isinstance(data["profile"], dict)
                or set(data["profile"]) != {"roles", "skills", "locations", "mode", "paused"}
                or not isinstance(data["expected_profile_version"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", data["expected_profile_version"])):
            raise ValueError("Expected complete profile and displayed version")
        return self.save_profile(user, data["profile"], expected_version=data["expected_profile_version"],
                                 recovery=recovery)

    def save_profile(self, user, raw, *, expected_version=None, recovery=False):
        if recovery and expected_version is None:
            raise ProfileEditConflict()
        p = profile(raw)
        rev = revision(p)
        payload = dump(p)
        with self.db() as db:
            current = db.execute("SELECT payload,rev FROM profiles WHERE user=?", (user,)).fetchone()
            if expected_version is not None:
                try:
                    existing = self._profile_row(db, user)
                except LookupError:
                    raise ProfileEditConflict() from None
                # Check the edit token and the current integrity state in the same
                # write transaction. Normal edits cannot silently repair corruption.
                degraded = stored_profile(existing["payload"], existing["rev"]) is None
                if existing["token"] != expected_version or degraded != recovery:
                    raise ProfileEditConflict()
            # A retry of an equivalent normalized profile must not empty the shortlist.
            # Check inside the same transaction as refresh and profile changes.
            if current and current["payload"] == payload and current["rev"] == rev:
                return self._profile_snapshot(db, user) if expected_version is not None else p
            if current is None:
                db.execute("INSERT INTO profile_generations VALUES(?,?)",
                           (user, secrets.token_hex(32)))
            db.execute("INSERT INTO profiles VALUES(?,?,?) ON CONFLICT(user) DO UPDATE SET "
                       "payload=excluded.payload,rev=excluded.rev", (user, payload, rev))
            db.execute("DELETE FROM shortlist WHERE user=?", (user,))
            db.execute("DELETE FROM models WHERE user=? AND rev<>?", (user, rev))
            if p["paused"]:
                db.execute("DELETE FROM satisfaction_interactions WHERE user=?", (user,))
                db.execute("DELETE FROM satisfaction_receipts WHERE user=?", (user,))
            return self._profile_snapshot(db, user) if expected_version is not None else p

    def delete_profile(self, user):
        with self.db() as db:
            db.execute("DELETE FROM outcome_event_times WHERE user=?", (user,))
            db.execute("DELETE FROM outcome_attribution WHERE user=?", (user,))
            for table in ("shortlist", "ratings", "rating_versions", "outcomes", "recommendations", "models",
                          "model_history", "satisfaction", "satisfaction_reasons", "satisfaction_preferences",
                          "satisfaction_prompts", "satisfaction_prompt_requests", "satisfaction_interactions",
                          "satisfaction_receipts", "matching_refresh_versions", "profile_generations", "profiles"):
                db.execute("DELETE FROM " + table + " WHERE user=?", (user,))

    def feedback(self, user, data, *, conditional_date=False, current_rating=False,
                 new_outcome=False):
        if not isinstance(data, dict):
            raise ValueError("Expected feedback object")
        if current_rating:
            required = {"recommendation_id", "rating", "expected_rating_version"}
            if set(data) not in (required, required | {"reason"}) or type(data["rating"]) is not int:
                raise ValueError("Expected current rating and version")
            expected_rating = data["expected_rating_version"]
            if expected_rating is not None and (not isinstance(expected_rating, str)
                    or not re.fullmatch(r"[0-9a-f]{64}", expected_rating)):
                raise ValueError("Invalid rating version")
        metadata_token = data.get("expected_history_metadata")
        if "expected_history_metadata" in data and (
                not (new_outcome or conditional_date) or not isinstance(metadata_token, str)
                or not re.fullmatch(r"[0-9a-f]{64}", metadata_token)):
            raise ValueError("Invalid history metadata token")
        fields = set(data) - {"expected_history_metadata"}
        if new_outcome:
            required = {"recommendation_id", "outcome"}
            if fields not in (required, required | {"outcome_at"}) or data["outcome"] is None:
                raise ValueError("Expected new outcome stage")
        if conditional_date:
            required = {"recommendation_id", "outcome", "outcome_at", "expected_outcome_at"}
            if fields not in (required, required | {"expected_outcome_version"}):
                raise ValueError("Expected explicit date and prior date")
            expected = data["expected_outcome_at"]
            if "expected_outcome_version" in data and (
                    not isinstance(data["expected_outcome_version"], str) or
                    not re.fullmatch(r"[0-9a-f]{64}", data["expected_outcome_version"])):
                raise ValueError("Invalid outcome date version")
            if expected is not None and (type(expected) is not int
                                         or not 0 < expected <= int(time.time())):
                raise ValueError("Invalid prior date")
        rating, reason, outcome = data.get("rating"), data.get("reason"), data.get("outcome")
        if rating is not None and (type(rating) is not int or rating not in (0, 1)):
            raise ValueError("Rating must be 0 or 1")
        if reason is not None and reason not in REASONS:
            raise ValueError("Invalid reason")
        if outcome is not None and outcome not in OUTCOMES:
            raise ValueError("Invalid outcome")
        if rating is None and outcome is None:
            raise ValueError("Specify rating or outcome")
        event_at = data.get("outcome_at")
        # Only the guarded correction route may explicitly clear a known date.
        # Omission on legacy/new-stage routes still preserves unknown/known times.
        clear_date = (conditional_date and outcome is not None and
                      event_at is None and expected is not None)
        if "outcome_at" in data and not clear_date and (
                outcome is None or type(event_at) is not int or not 0 < event_at <= int(time.time())):
            raise ValueError("outcome_at must be past or present Unix seconds with an outcome")
        rec_id = data.get("recommendation_id")
        if not isinstance(rec_id, str):
            raise ValueError("Recommendation ID required")
        with self.db() as db:
            rec = db.execute("SELECT * FROM recommendations WHERE user=? AND id=?",
                             (user, rec_id)).fetchone()
            now = time.time()
            if not rec and rating is None and outcome is not None:
                # A compact attribution is sufficient for a delayed funnel event,
                # but never for learning from an expired recommendation snapshot.
                rec = db.execute(
                    "SELECT job FROM outcome_attribution WHERE user=? AND id=? AND selected>=?",
                    (user, rec_id, now - OUTCOME_ATTRIBUTION_SECONDS)).fetchone()
            if not rec:
                raise LookupError("Recommendation not found")
            if metadata_token is not None:
                # Check under the write transaction; no read/write race and no
                # substitution of a different recommendation or source job.
                snapshot = rec["snapshot"] if "snapshot" in rec.keys() else None
                source = db.execute("SELECT payload FROM jobs WHERE id=?", (rec["job"],)).fetchone()
                archived = db.execute(
                    "SELECT title,company FROM outcome_attribution_display "
                    "WHERE id=? AND user=? AND job=?", (rec_id, user, rec["job"])).fetchone()
                metadata = self.history_metadata(rec_id, rec["job"], snapshot,
                                                 source["payload"] if source else None,
                                                 dict(archived) if archived else None)
                if not hmac.compare_digest(metadata["history_metadata_token"], metadata_token):
                    raise HistoryMetadataConflict()
            if current_rating:
                # Use the same transaction and eligibility rules as the current shortlist.
                current = db.execute(
                    "SELECT j.payload,d.digest AS source_digest,p.payload AS profile_payload "
                    "FROM shortlist s JOIN jobs j ON j.id=? "
                    "LEFT JOIN job_source_observations o ON o.id=j.id "
                    "LEFT JOIN job_source_revisions sr ON sr.id=j.id "
                    "LEFT JOIN job_source_payload_digests d ON d.id=j.id AND d.revision=sr.revision "
                    "JOIN profiles p ON p.user=s.user AND p.rev=? "
                    "WHERE s.user=? AND s.rec=? AND COALESCE(o.observed_at,j.seen) BETWEEN ? AND ? "
                    "AND CASE WHEN json_valid(j.payload) THEN json_extract(j.payload,'$.active') END=1",
                    (rec["job"], rec["rev"], user, rec_id, now - FRESH_SECONDS, now)).fetchone()
                decoded = current_snapshot(rec["snapshot"], rec["features"], rec["job"])
                p = stored_profile(current["profile_payload"], rec["rev"]) if current else None
                if (current is None or p is None or p["paused"] or decoded is None or
                        not unit_score(rec["base"]) or not unit_score(rec["score"]) or
                        not source_payload_intact(current["payload"], current["source_digest"]) or
                        stored_object(current["payload"]) != decoded[0]["job"] or
                        self.dismissed_jobs(db, user).get(rec["job"]) == decoded[0]["job"]):
                    raise CurrentRatingConflict()
                version = db.execute(
                    "SELECT token FROM rating_versions WHERE user=? AND job=? AND rev=?",
                    (user, rec["job"], rec["rev"])).fetchone()
                if (version["token"] if version else None) != expected_rating:
                    raise CurrentRatingConflict()
            if new_outcome and db.execute(
                    "SELECT 1 FROM outcomes WHERE user=? AND job=? AND stage=?",
                    (user, rec["job"], outcome)).fetchone():
                # A stale history view must not overwrite an already reported date.
                # This check shares the BEGIN IMMEDIATE transaction with the insert.
                raise OutcomeStageConflict()
            if conditional_date:
                current = db.execute(
                    "SELECT e.event_at,v.token FROM outcomes o LEFT JOIN outcome_event_times e "
                    "ON e.user=o.user AND e.job=o.job AND e.stage=o.stage "
                    "JOIN outcome_date_versions v ON v.user=o.user AND v.job=o.job AND v.stage=o.stage "
                    "WHERE o.user=? AND o.job=? AND o.stage=?",
                    (user, rec["job"], outcome)).fetchone()
                # The comparison and write share the BEGIN IMMEDIATE transaction.
                # A missing stage is not equivalent to an existing undated stage.
                if (current is None or current["event_at"] != expected or
                        ("expected_outcome_version" in data and
                         current["token"] != data["expected_outcome_version"])):
                    raise OutcomeDateConflict()
            if rating is not None:
                prior = db.execute(
                    "SELECT f.rating,r.features,r.base FROM ratings f "
                    "LEFT JOIN recommendations r ON r.id=f.rec AND r.user=f.user "
                    "WHERE f.user=? AND f.job=? AND f.rev=?",
                    (user, rec["job"], rec["rev"])).fetchone()
                db.execute("INSERT INTO ratings VALUES(?,?,?,?,?,?,?) "
                           "ON CONFLICT(user,job,rev) DO UPDATE SET rec=excluded.rec,"
                           "rating=excluded.rating,reason=excluded.reason,created=excluded.created "
                           "WHERE ratings.rating<>excluded.rating OR ratings.reason IS NOT excluded.reason "
                           "OR ratings.rec<>excluded.rec",
                           (user, rec["job"], rec["rev"], rec_id, rating, reason, now))
                # A corrected label or changed training features replace old evidence.
                # An identical retry or reason-only edit does not change learning.
                if prior is not None and (prior["rating"] != rating or
                        prior["features"] != rec["features"] or prior["base"] != rec["base"]):
                    self.invalidate_learned_model(db, user, rec["rev"])
            if outcome:
                inserted = db.execute("INSERT OR IGNORE INTO outcomes VALUES(?,?,?,?)",
                                      (user, rec["job"], outcome, now)).rowcount == 1
                # A newly reported undated stage must not inherit an orphaned
                # legacy date. Existing undated retries must preserve explicit dates.
                # An explicit candidate correction may backfill/replace the reported date.
                if clear_date or (inserted and event_at is None):
                    db.execute("DELETE FROM outcome_event_times WHERE user=? AND job=? AND stage=?",
                               (user, rec["job"], outcome))
                elif event_at is not None:
                    db.execute("INSERT INTO outcome_event_times VALUES(?,?,?,?) "
                               "ON CONFLICT(user,job,stage) DO UPDATE SET event_at=excluded.event_at "
                               "WHERE outcome_event_times.event_at<>excluded.event_at",
                               (user, rec["job"], outcome, event_at))
        return {"accepted": True}

    def dismissed_ratings(self, user):
        """List recent negative ratings for the current profile, not current vacancies."""
        with self.db(readonly=True) as db:
            rows = db.execute(
                "SELECT f.rec,f.reason,v.token,r.snapshot FROM ratings f "
                "JOIN profiles p ON p.user=f.user AND p.rev=f.rev "
                "JOIN recommendations r ON r.id=f.rec AND r.user=f.user AND r.rev=f.rev "
                "JOIN rating_versions v ON v.user=f.user AND v.job=f.job AND v.rev=f.rev "
                "WHERE f.user=? AND f.rating=0 ORDER BY f.created DESC,f.rec LIMIT 30",
                (user,)).fetchall()
            result = []
            for row in rows:
                j = json.loads(row["snapshot"])["job"]
                result.append({"recommendation_id": row["rec"], "rating_version": row["token"],
                               "title": j["title"], "company": j["company"], "reason": row["reason"]})
            return {"dismissed": result, "kind": "negative_ratings_not_current_vacancies"}

    def retract_rating(self, user, data):
        """Remove exactly the displayed negative rating, never fabricate a positive one."""
        if (not isinstance(data, dict) or set(data) != {"recommendation_id", "rating_version"}
                or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                       for v in data.values())):
            raise ValueError("Invalid rating retraction")
        with self.db() as db:
            rec = db.execute("SELECT job,rev FROM recommendations WHERE id=? AND user=?",
                             (data["recommendation_id"], user)).fetchone()
            if rec is None:
                raise LookupError("Recommendation not found")
            row = db.execute(
                "SELECT f.rec,f.rating,v.token FROM ratings f "
                "JOIN profiles p ON p.user=f.user AND p.rev=f.rev "
                "JOIN rating_versions v ON v.user=f.user AND v.job=f.job AND v.rev=f.rev "
                "WHERE f.user=? AND f.job=? AND f.rev=?",
                (user, rec["job"], rec["rev"])).fetchone()
            if (row is None or row["rec"] != data["recommendation_id"] or row["rating"] != 0
                    or not hmac.compare_digest(row["token"], data["rating_version"])):
                raise CurrentRatingConflict()
            db.execute("DELETE FROM ratings WHERE user=? AND job=? AND rev=?",
                       (user, rec["job"], rec["rev"]))
            # Retain a fresh opaque revision for the absent rating. Otherwise
            # a pre-rating callback could become valid again after undo (ABA).
            db.execute("INSERT INTO rating_versions VALUES(?,?,?,?)",
                       (user, rec["job"], rec["rev"], secrets.token_hex(32)))
            self.invalidate_learned_model(db, user, rec["rev"])
        return {"retracted": True}

    @staticmethod
    def invalidate_learned_model(db, user, rev):
        """Discard incumbent scores derived from replaced or withdrawn evidence."""
        model = db.execute("SELECT weights,version FROM models WHERE user=? AND rev=?",
                           (user, rev)).fetchone()
        # A damaged model must not prevent a candidate from correcting feedback.
        if model is not None and stored_weights(model["weights"], model["version"]) != {}:
            db.execute("DELETE FROM models WHERE user=? AND rev=?", (user, rev))
            db.execute("DELETE FROM shortlist WHERE user=?", (user,))

    @staticmethod
    def dismissed_jobs(db, user):
        """Negative relevance applies to the rated job content and current profile only."""
        rows = db.execute(
            "SELECT f.job,r.snapshot FROM ratings f "
            "JOIN profiles p ON p.user=f.user AND p.rev=f.rev "
            "JOIN recommendations r ON r.id=f.rec AND r.user=f.user AND r.rev=f.rev AND r.job=f.job "
            "WHERE f.user=? AND f.rating=0", (user,))
        dismissed = {}
        for row in rows:
            snapshot = stored_object(row["snapshot"])
            job = snapshot.get("job") if snapshot is not None else None
            if isinstance(job, dict) and job.get("id") == row["job"]:
                dismissed[row["job"]] = job
        return dismissed

    @staticmethod
    def _automatic_attempt(db):
        row = db.execute("SELECT value FROM state WHERE key='automatic_matching_attempt'").fetchone()
        return json.loads(row[0]) if row else None

    @staticmethod
    def _write_automatic_attempt(db, attempt):
        db.execute("INSERT INTO state VALUES('automatic_matching_attempt',?) "
                   "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (dump(attempt),))

    def _require_automatic_attempt(self, db, token):
        attempt = self._automatic_attempt(db)
        if not attempt or attempt["token"] != token or attempt["state"] != "running":
            raise SupersededAttempt("Automatic matching attempt superseded")
        return attempt

    def begin_automatic_attempt(self):
        token = secrets.token_hex(32)
        with self.db() as db:
            self._write_automatic_attempt(db, {"token": token, "started": time.time(), "state": "running"})
        return token

    def fail_automatic_attempt(self, token):
        with self.db() as db:
            attempt = self._automatic_attempt(db)
            if attempt and attempt["token"] == token and attempt["state"] == "running":
                self._write_automatic_attempt(db, dict(attempt, state="failed"))

    def refresh(self, *, feed_results=None, attempt_token=None):
        # A manual refresh has no evidence of a configured feed request.
        if feed_results is None:
            feed_status = "unknown"
        elif not feed_results:
            feed_status = "no_configured_feeds"
        else:
            failures = sum("error" in result for result in feed_results.values())
            feed_status = ("all_failed" if failures == len(feed_results) else
                           "partial_failure" if failures else "all_requests_succeeded")
        with self.db() as db:
            now = time.time()
            attempt = None
            if attempt_token is not None:
                attempt = self._require_automatic_attempt(db, attempt_token)
            job_rows = db.execute(
                "SELECT j.id,j.payload,o.observed_at,d.digest AS source_digest FROM jobs j "
                "LEFT JOIN job_source_observations o ON o.id=j.id "
                "LEFT JOIN job_source_revisions sr ON sr.id=j.id "
                "LEFT JOIN job_source_payload_digests d ON d.id=j.id AND d.revision=sr.revision "
                "WHERE COALESCE(o.observed_at,j.seen) BETWEEN ? AND ?", (now - FRESH_SECONDS, now))
            jobs, source_invalid = [], 0
            for row in job_rows:
                j = (stored_job(row["payload"], row["id"])
                     if source_payload_intact(row["payload"], row["source_digest"]) else None)
                if j is None:
                    source_invalid += 1
                elif j["active"]:
                    jobs.append((j, row["observed_at"]))
            for row in db.execute("SELECT * FROM profiles").fetchall():
                user, rev, p = row["user"], row["rev"], stored_profile(row["payload"], row["rev"])
                db.execute("DELETE FROM shortlist WHERE user=?", (user,))
                if p is None:
                    # No ranking or completion claim for damaged preferences.
                    db.execute("DELETE FROM matching_refresh_versions WHERE user=?", (user,))
                    continue
                if p["paused"]:
                    continue
                rows, invalid = learning_evidence(db.execute(
                    "SELECT f.job,f.rating,r.features,r.base,r.snapshot FROM ratings f "
                    "LEFT JOIN recommendations r ON r.id=f.rec AND r.user=f.user "
                    "AND r.rev=f.rev AND r.job=f.job "
                    "WHERE f.user=? AND f.rev=? ORDER BY f.job", (user, rev)))
                old = db.execute("SELECT * FROM models WHERE user=? AND rev=?", (user, rev)).fetchone()
                incumbent = stored_weights(old["weights"], old["version"]) if old else {}
                damaged_model = old is not None and (incumbent is None or stored_object(old["report"]) is None)
                # A corrupt incumbent is never used to score or challenge a new model.
                # Rebuild from valid ratings against the original baseline gate.
                weights = {} if damaged_model else incumbent
                evidence = digest({"valid": rows, "invalid_evidence": invalid}) if invalid else digest(rows)
                if not old or damaged_model or old["evidence"] != evidence:
                    previous = weights
                    if invalid:
                        # Even a previously promoted incumbent may depend on the
                        # damaged rows. Do not learn or retain it until evidence is usable.
                        weights = {}
                        report = {"train": sum(not holdout(r["job"]) for r in rows),
                                  "holdout": sum(holdout(r["job"]) for r in rows),
                                  "promoted": False, "invalid_evidence": invalid}
                    else:
                        weights, report = learn(rows, weights)
                    if damaged_model:
                        report["recovered_invalid_model"] = True
                    version = digest(weights)
                    db.execute("INSERT INTO models VALUES(?,?,?,?,?,?) ON CONFLICT(user) "
                               "DO UPDATE SET rev=excluded.rev,weights=excluded.weights,"
                               "version=excluded.version,evidence=excluded.evidence,report=excluded.report",
                               (user, rev, dump(weights), version, evidence, dump(report)))
                    if weights != previous:
                        db.execute("INSERT INTO model_history VALUES(?,?,?,?,?,?)",
                                   (user, rev, version, dump(weights), dump(report), now))
                version = digest(weights)
                generation = db.execute("SELECT token FROM profile_generations WHERE user=?",
                                        (user,)).fetchone()
                ranked = []
                dismissed = self.dismissed_jobs(db, user)
                for j, observed in jobs:
                    if dismissed.get(j["id"]) == j:
                        continue
                    match = features(p, j)
                    if match:
                        f, base, matched = match
                        ranked.append((score(base, f, weights), j["id"], j, f, base, matched, observed))
                # Only break exact relevance ties. Source observations are not
                # independently verified; receipt-only timestamps are not comparable.
                ranked.sort(key=lambda x: (-x[0], x[6] is None,
                                           -(x[6] or 0), x[1]))
                for pos, (s, jid, j, f, base, matched, _) in enumerate(ranked[:30]):
                    snapshot = {"job": j, "matched_skills": matched,
                                "missing_or_unlisted_skills": sorted(set(j["skills"]) - set(matched)),
                                "draft": ("Hello, I'm interested in the " + j["title"] + " position at " +
                                          j["company"] + ". " + ("My relevant skills include " +
                                          ", ".join(matched) + ". " if matched else "") +
                                          "Could we discuss the role and requirements?"),
                                "draft_requires_review": True}
                    identity = [user, rev, j, version]
                    if generation is not None:
                        identity.extend(("profile-generation-v1", generation["token"]))
                    # Only changed evidence needs a new ID on upgrade. Preserve
                    # previous snapshots and their ratings; never overwrite a
                    # skill-only explanation with newly recognized role evidence.
                    hyphen_roles = matched_roles(p, j, aliases=False, canonical=False)
                    if hyphen_roles != matched_roles(p, j, normalize=False, canonical=False):
                        identity.append("role-hyphen-equivalence-v1")
                    original_alias_roles = matched_roles(p, j, extended_aliases=False, canonical=False)
                    if original_alias_roles != hyphen_roles:
                        identity.append("role-alias-equivalence-v1")
                    legacy_roles = matched_roles(p, j, canonical=False)
                    if legacy_roles != original_alias_roles:
                        identity.append("role-alias-equivalence-v2")
                    prior_canonical_roles = matched_roles(p, j, mark_boundaries=False)
                    if prior_canonical_roles != legacy_roles:
                        identity.append("role-canonical-equivalence-v1")
                    if [x[5:] for x in f if x.startswith("role:")] != prior_canonical_roles:
                        identity.append("role-mark-boundary-v1")
                    if matched != sorted(set(p["skills"]) & set(j["skills"])):
                        identity.append("skill-canonical-equivalence-v1")
                    counts = skill_scoring_counts(matched, j["skills"])
                    if counts != (len(matched), len(j["skills"])):
                        identity.append("distinct-skill-scoring-v1")
                        snapshot["skill_scoring_counts"] = {
                            "matched": counts[0], "listed": counts[1]}
                    rid = digest(identity)
                    db.execute("INSERT OR IGNORE INTO recommendations VALUES(?,?,?,?,?,?,?,?,?,?)",
                               (rid, user, jid, rev, dump(f), base, s, version, dump(snapshot), now))
                    db.execute("INSERT INTO shortlist VALUES(?,?,?)", (user, pos, rid))
                    db.execute("INSERT INTO outcome_attribution VALUES(?,?,?,?) "
                               "ON CONFLICT(id) DO UPDATE SET selected=excluded.selected",
                               (rid, user, jid, now))
                    db.execute("INSERT INTO outcome_attribution_provenance VALUES(?, 'ranking_selection')",
                               (rid,))
                # Record completion even when ranking produced zero results. This
                # commits atomically with the shortlist, never on an aborted cycle.
                db.execute("INSERT INTO matching_refresh_versions SELECT user,token "
                           "FROM profile_edit_versions WHERE user=? "
                           "ON CONFLICT(user) DO UPDATE SET token=excluded.token", (user,))
            # Before expiring full snapshots, preserve only the minimal outcome key.
            # For pre-upgrade rows the creation time is the conservative fallback:
            # do not invent a later selection or a candidate impression.
            cutoff = now - SNAPSHOT_RETENTION_SECONDS
            attribution_cutoff = now - OUTCOME_ATTRIBUTION_SECONDS
            # Mark only genuinely new fallback keys, in the same write transaction.
            # Existing keys, including unknown legacy ones, must not be relabeled.
            db.execute("INSERT OR IGNORE INTO outcome_attribution_provenance "
                       "SELECT id,'snapshot_creation' FROM recommendations "
                       "WHERE created<? AND created>=? AND id NOT IN "
                       "(SELECT rec FROM ratings UNION SELECT rec FROM shortlist) "
                       "AND id NOT IN (SELECT id FROM outcome_attribution)",
                       (cutoff, attribution_cutoff))
            db.execute("INSERT OR IGNORE INTO outcome_attribution "
                       "SELECT id,user,job,created FROM recommendations "
                       "WHERE created<? AND created>=? AND id NOT IN "
                       "(SELECT rec FROM ratings UNION SELECT rec FROM shortlist)",
                       (cutoff, attribution_cutoff))
            db.execute("DELETE FROM recommendations WHERE created<? AND id NOT IN "
                       "(SELECT rec FROM ratings UNION SELECT rec FROM shortlist)", (cutoff,))
            db.execute("DELETE FROM outcome_attribution WHERE selected<?", (attribution_cutoff,))
            db.execute("INSERT INTO state VALUES('last_cycle',?) ON CONFLICT(key) DO UPDATE "
                       "SET value=excluded.value", (str(now),))
            # Bind source-request evidence to the committed ranking, not the
            # separately reported admin feed attempt (which can precede a failure).
            db.execute("INSERT INTO state VALUES('matching_cycle_evidence',?) "
                       "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (dump({"cycle": now, "feed_status": feed_status,
                               "source_integrity_degraded": bool(source_invalid)}),))
            if attempt is not None:
                self._write_automatic_attempt(db, dict(attempt, state="completed"))

    def recommendations(self, user):
        with self.db(readonly=True) as db:
            row = db.execute("SELECT payload,rev FROM profiles WHERE user=?", (user,)).fetchone()
            if row is None or stored_profile(row["payload"], row["rev"]) is None:
                return []
            return self._recommendations(db, user)[0]

    def recommendation_view(self, user, interval=300):
        """Candidate-scoped shortlist and readiness from one read transaction."""
        with self.db(readonly=True) as db:
            row = db.execute(
                "SELECT p.payload,p.rev,v.token AS current_version,m.token AS completed_version "
                "FROM profiles p LEFT JOIN profile_edit_versions v ON v.user=p.user "
                "LEFT JOIN matching_refresh_versions m ON m.user=p.user WHERE p.user=?",
                (user,)).fetchone()
            p = stored_profile(row["payload"], row["rev"]) if row is not None else None
            profile_degraded = row is not None and p is None
            items, invalid_records = ([], 0) if profile_degraded else self._recommendations(db, user)
            if row is None:
                state = "profile_required"
            elif profile_degraded:
                state = "awaiting_refresh"
            elif p["paused"]:
                state = "paused"
            elif items:
                state = "ready"
            elif (row["current_version"] is None or
                  row["current_version"] != row["completed_version"]):
                state = "awaiting_refresh"
            else:
                state = "no_current_matches"
            cycle = None
            source_degraded = False
            if (state in ("ready", "no_current_matches") and row["current_version"] is not None
                    and row["current_version"] == row["completed_version"]):
                evidence = {r["key"]: r["value"] for r in db.execute(
                    "SELECT key,value FROM state WHERE key IN ('last_cycle','matching_cycle_evidence')")}
                if "last_cycle" in evidence and "matching_cycle_evidence" in evidence:
                    recorded = json.loads(evidence["matching_cycle_evidence"])
                    stamp = float(evidence["last_cycle"])
                    age = time.time() - stamp
                    # Do not attribute evidence from a legacy writer or a future clock.
                    if recorded["cycle"] == stamp and 0 < stamp <= 253402300799 and age >= 0:
                        cycle = {"evaluated_at": int(stamp),
                                 "freshness": "recent" if age < 3 * interval + 120 else "stale",
                                 "feed_status": recorded["feed_status"]}
                        source_degraded = recorded.get("source_integrity_degraded") is True
            attempt_view = None
            if state not in ("paused", "profile_required"):
                attempt = self._automatic_attempt(db)
                if attempt:
                    stamp = attempt["started"]
                    age = time.time() - stamp
                    if 0 < stamp <= 253402300799 and age >= 0:
                        phase = attempt["state"]
                        if phase == "running" and age >= 3 * interval + 120:
                            phase = "completion_unconfirmed"
                        attempt_view = {"started_at": int(stamp), "state": phase}
            result = {"recommendations": items, "matching_state": state, "matching_cycle": cycle,
                      "automatic_matching_attempt": attempt_view}
            # Additive diagnostics; no candidate identifiers or raw damaged values.
            if invalid_records and state not in ("paused", "profile_required"):
                result["shortlist_invalid_records"] = invalid_records
            if source_degraded:
                result["source_integrity_degraded"] = True
            if profile_degraded:
                result["profile_integrity_degraded"] = True
            return result

    def _recommendations(self, db, user):
        now = time.time()
        rows = db.execute("SELECT r.*,j.payload AS current_job,j.seen AS received_at,"
                          "json_valid(j.payload) AS source_json_valid,d.digest AS source_digest,"
                          "o.observed_at AS source_observed_at,v.token AS rating_version FROM shortlist s "
                          "JOIN recommendations r ON r.id=s.rec "
                          "JOIN jobs j ON j.id=r.job LEFT JOIN job_source_observations o ON o.id=j.id "
                          "LEFT JOIN job_source_revisions sr ON sr.id=j.id "
                          "LEFT JOIN job_source_payload_digests d ON d.id=j.id AND d.revision=sr.revision "
                          "LEFT JOIN rating_versions v ON v.user=r.user AND v.job=r.job AND v.rev=r.rev "
                          "WHERE s.user=? AND r.user=? AND COALESCE(o.observed_at,j.seen) BETWEEN ? AND ? "
                          "AND (d.digest IS NOT NULL OR CASE WHEN json_valid(j.payload) "
                          "THEN json_extract(j.payload,'$.active') ELSE 1 END=1) ORDER BY s.position",
                          (user, user, now - FRESH_SECONDS, now))
        dismissed = self.dismissed_jobs(db, user)
        results, invalid_records = [], 0
        for r in rows:
            if (not r["source_json_valid"] or
                    not source_payload_intact(r["current_job"], r["source_digest"])):
                invalid_records += 1
                continue
            current_job = stored_object(r["current_job"])
            # A verified legitimate closure is not a damaged shortlist record.
            if (r["source_digest"] is not None and current_job is not None
                    and current_job.get("active") is False):
                continue
            decoded = current_snapshot(r["snapshot"], r["features"], r["job"])
            if current_job is None or decoded is None:
                invalid_records += 1
                continue
            snapshot, evidence = decoded
            # A normal source edit or dismissal is not a data-integrity failure.
            if (snapshot["job"] != current_job or
                    dismissed.get(r["job"]) == snapshot["job"]):
                continue
            if not unit_score(r["base"]) or not unit_score(r["score"]):
                invalid_records += 1
                continue
            # Explain the evidence actually used for this stored recommendation.
            # Do not recompute it against a newer profile or model.
            matched_roles = [f[5:] for f in evidence if f.startswith("role:")]
            listed = len(snapshot["job"]["skills"])
            matched = len(snapshot["matched_skills"])
            baseline = round(r["base"], 4)
            final = round(r["score"], 4)
            explanation = {"matched_role_phrases": matched_roles,
                           "matched_skill_count": matched, "listed_skill_count": listed,
                           "listed_skill_coverage": round(matched / listed, 4) if listed else None,
                           "baseline_score": baseline,
                           "personalization_adjustment": round(final - baseline, 4),
                           "score_kind": "heuristic_relevance_not_probability"}
            if "skill_scoring_counts" in snapshot:
                explanation["distinct_skill_scoring"] = snapshot["skill_scoring_counts"]
            observed = r["source_observed_at"]
            freshness = {"basis": "source_reported_observation" if observed is not None else "receipt_only",
                         "timestamp": observed if observed is not None else r["received_at"],
                         "independently_verified": False}
            results.append({"recommendation_id": r["id"], "score": final,
                            "model_version": r["version"], **snapshot,
                            "rating_version": r["rating_version"],
                            "match_explanation": explanation, "source_freshness": freshness})
        return results, invalid_records

    @staticmethod
    def history_metadata(rec_id, job_id, snapshot, payload, archived=None):
        """Bind the displayed identity, not current availability or outcome state."""
        def decode(raw, *, nested=False):
            if raw is None:
                return None
            try:
                value = json.loads(raw)
            except (ValueError, TypeError, RecursionError):
                return None
            return value.get("job") if nested and isinstance(value, dict) else (None if nested else value)

        def labels(value):
            if not isinstance(value, dict):
                return None
            result = {key: value.get(key) for key in ("title", "company")}
            if any(not isinstance(label, str) or not label.strip() or len(label) > 200
                   for label in result.values()):
                return None
            try:
                for label in result.values():
                    label.encode("utf-8")
            except UnicodeEncodeError:
                return None
            return result

        # A damaged snapshot must not make every historical outcome inaccessible.
        # Never combine labels from different records or present live data as history.
        meta = labels(decode(snapshot, nested=True)) or labels(archived)
        basis = "recommendation_snapshot"
        if meta is None:
            meta = labels(decode(payload))
            basis = "latest_source_record_not_historical" if meta is not None else "unavailable"
        display = {**(meta or {"title": None, "company": None}), "metadata_basis": basis}
        return {**display, "history_metadata_token": digest([rec_id, job_id, display])}

    def recommendation_history(self, user, limit=50, after=None):
        """Bounded, candidate-scoped job history; not an active shortlist."""
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Invalid history limit")
        if after is not None and (not isinstance(after, str) or
                                  not re.fullmatch(r"[0-9a-f]{64}", after)):
            raise ValueError("Invalid history cursor")
        cutoff = time.time() - OUTCOME_ATTRIBUTION_SECONDS
        # Legacy snapshots without an attribution key have only a creation
        # timestamp. Never substitute a later date for historical selection.
        cte = """
            WITH eligible AS (
                SELECT a.id,a.job,a.selected,
                       CASE WHEN p.basis='snapshot_creation' THEN 'snapshot_creation'
                            ELSE 'last_selection' END AS basis,
                       COALESCE(p.basis,'unknown') AS provenance
                FROM outcome_attribution a
                LEFT JOIN outcome_attribution_provenance p ON p.id=a.id
                WHERE a.user=? AND a.selected>=?
                UNION ALL
                SELECT r.id,r.job,r.created,'snapshot_creation' AS basis,
                       'snapshot_creation' AS provenance
                FROM recommendations r WHERE r.user=? AND r.created>=?
                  AND NOT EXISTS (SELECT 1 FROM outcome_attribution a WHERE a.id=r.id)
            ), ranked AS (
                SELECT *, ROW_NUMBER() OVER (
                    PARTITION BY job ORDER BY selected DESC,id DESC) AS n
                FROM eligible
            )
        """
        args = (user, cutoff, user, cutoff)
        with self.db(readonly=True) as db:
            if after is not None and not db.execute(
                    cte + "SELECT 1 FROM ranked WHERE n=1 AND id=?", (*args, after)).fetchone():
                raise LookupError("History cursor not found")
            rows = db.execute(cte + """
                , identity_labels AS (
                    SELECT e.job,
                           COALESCE(json_extract(CASE WHEN json_valid(r.snapshot) THEN r.snapshot END,
                               '$.job.title'),d.title) AS title,
                           COALESCE(json_extract(CASE WHEN json_valid(r.snapshot) THEN r.snapshot END,
                               '$.job.company'),d.company) AS company
                    FROM eligible e
                    LEFT JOIN recommendations r ON r.id=e.id AND r.user=?
                    LEFT JOIN outcome_attribution_display d ON d.id=e.id AND d.user=? AND d.job=e.job
                ), distinct_labels AS (
                    SELECT DISTINCT job,title,company FROM identity_labels
                    WHERE typeof(title)='text' AND typeof(company)='text'
                ), ambiguous_jobs AS (
                    SELECT job FROM distinct_labels GROUP BY job HAVING COUNT(*)>1
                )
                SELECT h.*,r.snapshot,j.payload,d.title AS archived_title,d.company AS archived_company,
                       a.job IS NOT NULL AS source_identity_ambiguous
                FROM ranked h LEFT JOIN ambiguous_jobs a ON a.job=h.job
                LEFT JOIN recommendations r ON r.id=h.id AND r.user=?
                LEFT JOIN jobs j ON j.id=h.job
                LEFT JOIN outcome_attribution_display d ON d.id=h.id AND d.user=?
                    AND d.job=h.job
                WHERE h.n=1 AND (? IS NULL OR (h.selected,h.id) <
                    (SELECT selected,id FROM ranked WHERE n=1 AND id=?))
                ORDER BY h.selected DESC,h.id DESC LIMIT ?
            """, (*args, user, user, user, user, after, after, limit + 1)).fetchall()
            items = []
            for row in rows[:limit]:
                archived = ({"title": row["archived_title"], "company": row["archived_company"]}
                            if row["archived_title"] is not None else None)
                metadata = self.history_metadata(row["id"], row["job"],
                                                 row["snapshot"], row["payload"], archived)
                stage_rows = db.execute(
                    "SELECT o.stage,e.event_at,v.token FROM outcomes o "
                    "LEFT JOIN outcome_event_times e ON e.user=o.user AND e.job=o.job "
                    "AND e.stage=o.stage JOIN outcome_date_versions v "
                    "ON v.user=o.user AND v.job=o.job AND v.stage=o.stage "
                    "WHERE o.user=? AND o.job=? ORDER BY o.stage", (user, row["job"])).fetchall()
                events = {r["stage"]: r["event_at"] for r in stage_rows}
                versions = {r["stage"]: r["token"] for r in stage_rows}
                items.append({"recommendation_id": row["id"], "source_job_id": row["job"],
                              **metadata, "selected_at": row["selected"],
                              "selection_time_basis": row["basis"],
                              "selection_time_provenance": row["provenance"],
                              # Distinct recorded labels are evidence of ambiguity,
                              # not proof that a provider reused the opening ID.
                              "source_identity_ambiguous": bool(row["source_identity_ambiguous"]),
                              "reported_outcomes": list(events),
                              "outcome_event_times": events, "outcome_date_versions": versions})
            return {"history": items, "kind": "historical_selections_not_current_vacancies",
                    "next_cursor": rows[limit - 1]["id"] if len(rows) > limit else None}

    @staticmethod
    def application_timing(db, user, stage, *, as_of=None):
        """Paired, candidate-reported event times only; never infer dates from receipt."""
        if stage not in ("interview", "offer"):
            raise ValueError("Unsupported timing stage")
        as_of = int(time.time()) if as_of is None else as_of
        rows = db.execute(
            "SELECT a.event_at AS applied_at,e.event_at AS end_at "
            "FROM outcomes o "
            "LEFT JOIN outcomes p ON p.user=o.user AND p.job=o.job AND p.stage='applied' "
            "LEFT JOIN outcome_event_times a ON a.user=p.user AND a.job=p.job AND a.stage=p.stage "
            "LEFT JOIN outcome_event_times e ON e.user=o.user AND e.job=o.job "
            "AND e.stage=o.stage "
            "WHERE o.user=? AND o.stage=?", (user, stage))
        durations = []
        missing = invalid = reversed_order = total = 0
        for row in rows:
            total += 1
            start, end = row["applied_at"], row["end_at"]
            if start is None or end is None:
                missing += 1
            elif not all(type(stamp) is int and 0 < stamp <= as_of for stamp in (start, end)):
                # A clock rollback or malformed legacy row is not a measured pair.
                # Keep the existing partition: invalid is a subset of missing/unusable.
                missing += 1
                invalid += 1
            elif end < start:
                reversed_order += 1
            else:
                durations.append(end - start)
        return {"basis": "candidate_reported_event_time", "verified": False,
                f"{stage}s_reported": total, f"paired_{stage}s": len(durations),
                "missing_event_times": missing, "invalid_event_times": invalid,
                "out_of_order": reversed_order,
                f"median_applied_to_{stage}_seconds": median(durations) if durations else None}

    @staticmethod
    def interview_timing(db, user, *, as_of=None):
        return Store.application_timing(db, user, "interview", as_of=as_of)

    def satisfaction_preferences(self, user, data=None):
        """Opt-in for optional in-product prompts, independent of voluntary ratings."""
        if data is not None and (not isinstance(data, dict) or set(data) != {"enabled"}
                                 or type(data["enabled"]) is not bool):
            raise ValueError("Expected boolean enabled")
        with self.db(readonly=data is None) as db:
            if not db.execute("SELECT 1 FROM profiles WHERE user=?", (user,)).fetchone():
                raise LookupError("Profile not found")
            if data is not None:
                db.execute("INSERT INTO satisfaction_preferences VALUES(?,?) "
                           "ON CONFLICT(user) DO UPDATE SET enabled=excluded.enabled",
                           (user, int(data["enabled"])))
                if not data["enabled"]:
                    db.execute("DELETE FROM satisfaction_interactions WHERE user=?", (user,))
                    db.execute("DELETE FROM satisfaction_receipts WHERE user=?", (user,))
            row = db.execute("SELECT enabled FROM satisfaction_preferences WHERE user=?",
                             (user,)).fetchone()
            return {"enabled": bool(row and row["enabled"])}

    def satisfaction_prompt(self, user, data):
        """Reserve once; recover the same pending question for an explicit request ID."""
        if (not isinstance(data, dict) or "context" not in data
                or set(data) - {"context", "request_id"}
                or not isinstance(data["context"], str) or data["context"] not in PROMPT_CONTEXTS):
            raise ValueError("Expected known prompt context")
        request_id = data.get("request_id")
        if "request_id" in data and (not isinstance(request_id, str)
                                     or not re.fullmatch(r"[0-9a-f]{48}", request_id)):
            raise ValueError("Invalid prompt request ID")
        area = PROMPT_CONTEXTS[data["context"]]
        with self.db() as db:
            p = db.execute("SELECT payload FROM profiles WHERE user=?", (user,)).fetchone()
            if not p:
                raise LookupError("Profile not found")
            pref = db.execute("SELECT enabled FROM satisfaction_preferences WHERE user=?",
                              (user,)).fetchone()
            if not pref or not pref["enabled"] or json.loads(p["payload"])["paused"]:
                return {"prompt": None}
            now = time.time()
            if request_id is not None:
                retry = db.execute(
                    "SELECT q.area,p.issued,i.token,i.phase FROM satisfaction_prompt_requests q "
                    "JOIN satisfaction_prompts p USING(user,release,area) "
                    "LEFT JOIN satisfaction_interactions i USING(user,release,area) "
                    "WHERE q.user=? AND q.release=? AND q.request_id=?",
                    (user, self.release, request_id)).fetchone()
                if retry:
                    if (retry["area"] == area and retry["phase"] == "rating"
                            and 0 <= now - retry["issued"] < PROMPT_RECOVERY_SECONDS):
                        return self.prompt_response(area, retry["token"])
                    return {"prompt": None}
            last = db.execute("SELECT MAX(issued) FROM satisfaction_prompts WHERE user=?",
                              (user,)).fetchone()[0]
            if last is not None and now - last < PROMPT_COOLDOWN:
                return {"prompt": None}
            if db.execute("SELECT 1 FROM satisfaction WHERE user=? AND release=? AND area=? "
                          "UNION ALL SELECT 1 FROM satisfaction_prompts "
                          "WHERE user=? AND release=? AND area=?",
                          (user, self.release, area, user, self.release, area)).fetchone():
                return {"prompt": None}
            db.execute("INSERT INTO satisfaction_prompts VALUES(?,?,?,?)",
                       (user, self.release, area, now))
            token = secrets.token_hex(24)
            db.execute("INSERT INTO satisfaction_interactions VALUES(?,?,?,?,?)",
                       (user, self.release, area, token, "rating"))
            if request_id is not None:
                db.execute("INSERT INTO satisfaction_prompt_requests VALUES(?,?,?,?)",
                           (user, self.release, area, request_id))
            return self.prompt_response(area, token)

    def prompt_response(self, area, token):
        return {"prompt": {"release": self.release, "area": area, "interaction_token": token,
                           "question_key": "satisfaction." + area,
                           "question": PROMPT_QUESTIONS[area],
                           "rating_min": 1, "rating_max": 5, "skippable": True}}

    def skip_satisfaction(self, user, data):
        """Dismiss only the identified callback; preserve reservation and answer."""
        if (not isinstance(data, dict) or set(data) != {"release", "area", "interaction_token"}
                or not isinstance(data["release"], str)
                or not isinstance(data["area"], str) or data["area"] not in SATISFACTION_AREAS
                or not isinstance(data["interaction_token"], str)
                or not re.fullmatch(r"[0-9a-f]{48}", data["interaction_token"])):
            raise ValueError("Invalid skip request")
        if data["release"] != self.release:
            return {"skipped": False}
        with self.db() as db:
            deleted = db.execute(
                "DELETE FROM satisfaction_interactions WHERE user=? AND release=? AND area=? AND token=?",
                (user, self.release, data["area"], data["interaction_token"])).rowcount
        return {"skipped": bool(deleted)}

    def satisfaction(self, user, data):
        """Explicit rating with an optional structured reason for a non-positive response."""
        required = {"release", "area", "rating"}
        if (not isinstance(data, dict) or not required <= set(data)
                or set(data) - required - {"reason", "interaction_token"}):
            raise ValueError("Expected release, area, rating and optional reason")
        if data["release"] != self.release:
            raise ValueError("Feedback release does not match the current service")
        area, rating = data["area"], data["rating"]
        if area not in SATISFACTION_AREAS or type(rating) is not int or not 1 <= rating <= 5:
            raise ValueError("Invalid satisfaction area or rating")
        reason = data.get("reason")
        if reason is not None and (rating >= 4 or not isinstance(reason, str)
                                   or reason not in SATISFACTION_REASONS[area]):
            raise ValueError("Invalid satisfaction reason")
        key = (user, self.release, area)
        guarded = "interaction_token" in data
        token = data.get("interaction_token")
        if guarded and (not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{48}", token)):
            raise ValueError("Invalid interaction token")
        next_token = None
        with self.db() as db:
            p = db.execute("SELECT payload FROM profiles WHERE user=?", (user,)).fetchone()
            if not p:
                raise LookupError("Profile not found")
            previous = db.execute("SELECT rating FROM satisfaction WHERE user=? AND release=? AND area=?",
                                  key).fetchone()
            if guarded:
                pref = db.execute("SELECT enabled FROM satisfaction_preferences WHERE user=?", (user,)).fetchone()
                active = db.execute("SELECT token,phase FROM satisfaction_interactions "
                                    "WHERE user=? AND release=? AND area=?", key).fetchone()
                phase = "reason" if "reason" in data else "rating"
                if (not pref or not pref["enabled"] or json.loads(p["payload"])["paused"]
                        or not active or active["token"] != token or active["phase"] != phase
                        or (phase == "rating" and previous)
                        or (phase == "reason" and (reason is None or not previous
                                                   or previous["rating"] != rating))):
                    raise StaleInteraction()
            if not guarded:
                db.execute("DELETE FROM satisfaction_receipts WHERE user=? AND release=? AND area=?", key)
            # Any accepted direct answer or guarded callback invalidates older callbacks.
            db.execute("DELETE FROM satisfaction_interactions WHERE user=? AND release=? AND area=?", key)
            db.execute("INSERT INTO satisfaction VALUES(?,?,?,?,?) "
                       "ON CONFLICT(user,release,area) DO UPDATE SET "
                       "rating=excluded.rating,created=excluded.created "
                       "WHERE satisfaction.rating<>excluded.rating",
                       (*key, rating, time.time()))
            # A same-rating network retry without a reason preserves the prior answer.
            # Explicit null or a changed rating invalidates an old explanation.
            if (rating >= 4 or ("reason" in data and reason is None)
                    or (previous and previous["rating"] != rating)):
                db.execute("DELETE FROM satisfaction_reasons WHERE user=? AND release=? AND area=?", key)
            if reason is not None:
                db.execute("INSERT INTO satisfaction_reasons VALUES(?,?,?,?) "
                           "ON CONFLICT(user,release,area) DO UPDATE SET reason=excluded.reason",
                           (*key, reason))
            saved = db.execute("SELECT 1 FROM satisfaction_reasons WHERE user=? AND release=? AND area=?",
                               key).fetchone()
            if guarded and "reason" not in data and rating <= 3 and not saved:
                next_token = secrets.token_hex(24)
                db.execute("INSERT INTO satisfaction_interactions VALUES(?,?,?,?,?)",
                           (*key, next_token, "reason"))
            if guarded:
                db.execute("INSERT INTO satisfaction_receipts VALUES(?,?,?,?,?,?,?) "
                           "ON CONFLICT(user,release,area,phase) DO UPDATE SET "
                           "token_hash=excluded.token_hash,next_hash=excluded.next_hash,created=excluded.created",
                           (*key, phase, digest(token), digest(next_token) if next_token else None, time.time()))
        result = {"accepted": True, "release": self.release}
        if rating <= 3 and not saved:
            # Render only in the current voluntary rating interaction; no message is sent.
            result["follow_up"] = {"release": self.release, "area": area, "rating": rating,
                                   "question_key": "satisfaction.reason." + area,
                                   "question": "What could we improve?",
                                   "reason_codes": list(SATISFACTION_REASONS[area]),
                                   "skippable": True}
            if next_token is not None:
                result["follow_up"]["interaction_token"] = next_token
        return result

    def satisfaction_receipt(self, user, data):
        """Confirm an original guarded operation without replaying its write."""
        if (not isinstance(data, dict) or set(data) != {"release", "area", "interaction_token"}
                or not isinstance(data["release"], str)
                or not isinstance(data["area"], str) or data["area"] not in SATISFACTION_AREAS
                or not isinstance(data["interaction_token"], str)
                or not re.fullmatch(r"[0-9a-f]{48}", data["interaction_token"])):
            raise ValueError("Invalid receipt request")
        if data["release"] != self.release:
            return {"accepted": False}
        area = data["area"]
        key = (user, self.release, area)
        with self.db(readonly=True) as db:
            row = db.execute("SELECT next_hash,created FROM satisfaction_receipts "
                             "WHERE user=? AND release=? AND area=? AND token_hash=?",
                             (*key, digest(data["interaction_token"]))).fetchone()
            if not row or not 0 <= time.time() - row["created"] < PROMPT_RECOVERY_SECONDS:
                return {"accepted": False}
            result = {"accepted": True, "release": self.release}
            if row["next_hash"]:
                active = db.execute("SELECT token,phase FROM satisfaction_interactions "
                                    "WHERE user=? AND release=? AND area=?", key).fetchone()
                if active and active["phase"] == "reason" and digest(active["token"]) == row["next_hash"]:
                    rating = db.execute("SELECT rating FROM satisfaction WHERE user=? AND release=? AND area=?",
                                        key).fetchone()
                    if rating:
                        result["follow_up"] = {"release": self.release, "area": area, "rating": rating["rating"],
                                               "question_key": "satisfaction.reason." + area,
                                               "question": "What could we improve?",
                                               "reason_codes": list(SATISFACTION_REASONS[area]),
                                               "skippable": True, "interaction_token": active["token"]}
            return result

    def satisfaction_report(self):
        """Private release-level aggregates. Missing/undersized cohorts are not success."""
        with self.db(readonly=True) as db:
            rows = db.execute("SELECT area,COUNT(*) n,SUM(rating>=4) positive,"
                              "SUM(rating<=2) negative FROM satisfaction "
                              "WHERE release=? GROUP BY area", (self.release,)).fetchall()
            reason_rows = db.execute(
                "SELECT r.area,r.reason,COUNT(*) n FROM satisfaction_reasons r "
                "JOIN satisfaction s ON s.user=r.user AND s.release=r.release AND s.area=r.area "
                "WHERE r.release=? AND s.rating<=3 GROUP BY r.area,r.reason HAVING COUNT(*)>=?",
                (self.release, SATISFACTION_MIN_RESPONDENTS)).fetchall()
        reasons = {}
        for r in reason_rows:
            if r["reason"] in SATISFACTION_REASONS.get(r["area"], ()):
                reasons.setdefault(r["area"], []).append({"code": r["reason"], "respondents": r["n"]})
        grouped = {r["area"]: r for r in rows}
        areas = {}
        for area in SATISFACTION_AREAS:
            r = grouped.get(area)
            if not r or r["n"] < SATISFACTION_MIN_RESPONDENTS:
                areas[area] = {"state": "insufficient_evidence"}
                continue
            ratio = r["positive"] / r["n"]
            areas[area] = {"state": "target_met" if ratio >= SATISFACTION_TARGET else "needs_improvement",
                           "respondents": r["n"], "positive_share": round(ratio, 4),
                           "negative_share": round(r["negative"] / r["n"], 4)}
            if area in reasons:
                areas[area]["reported_reasons"] = sorted(reasons[area],
                                                        key=lambda r: (-r["respondents"], r["code"]))
        return {"release": self.release, "target_positive_share": SATISFACTION_TARGET,
                "min_respondents": SATISFACTION_MIN_RESPONDENTS, "areas": areas}

    def satisfaction_comparison(self, data):
        """Private paired repeat-rating evidence; never a causal release estimate."""
        if not isinstance(data, dict) or set(data) != {"baseline_release"}:
            raise ValueError("Expected baseline release")
        baseline = identifier(data["baseline_release"])
        if baseline == self.release:
            raise ValueError("Baseline must differ from current release")
        with self.db(readonly=True) as db:
            rows = db.execute(
                "SELECT c.area,COUNT(*) n,AVG(c.rating-b.rating) mean_change,"
                "SUM(c.rating>=4) current_positive,SUM(b.rating>=4) baseline_positive "
                "FROM satisfaction c JOIN satisfaction b ON c.user=b.user AND c.area=b.area "
                "WHERE c.release=? AND b.release=? AND c.created>b.created GROUP BY c.area",
                (self.release, baseline)).fetchall()
        grouped = {row["area"]: row for row in rows}
        areas = {}
        for area in SATISFACTION_AREAS:
            row = grouped.get(area)
            if not row or row["n"] < SATISFACTION_MIN_RESPONDENTS:
                areas[area] = {"state": "insufficient_evidence"}
                continue
            n = row["n"]
            areas[area] = {
                "state": "descriptive_only", "paired_respondents": n,
                "mean_rating_change": round(row["mean_change"], 4),
                "positive_share_change": round((row["current_positive"] -
                                                row["baseline_positive"]) / n, 4),
            }
        return {"release": self.release, "baseline_release": baseline,
                "basis": "same_candidate_area_later_reported_rating",
                "causal_effect_established": False,
                "min_respondents": SATISFACTION_MIN_RESPONDENTS, "areas": areas}

    def improvement_candidates(self):
        """Private, read-only triage; never create an issue or disclose individual answers."""
        report = self.satisfaction_report()
        candidates = []
        for area, result in report["areas"].items():
            if result["state"] != "needs_improvement":
                continue
            title, test = IMPROVEMENT_HYPOTHESES[area]
            candidates.append({
                # Stable across releases so a maintainer can reuse an open task.
                "dedup_key": "recruiting-satisfaction:" + area,
                "area": area,
                "private_evidence": dict(result),
                # Constant templates deliberately exclude release IDs and aggregate values.
                "issue_draft": {
                    "title": title,
                    "body": ("Hypothesis requiring maintainer validation, not a diagnosed defect. "
                             + test + " Do not expose candidate data or send applications. "
                             "After reviewed release, collect new opt-in ratings for this area; "
                             "CI alone does not establish satisfaction."),
                },
            })
        candidates.sort(key=lambda c: (c["private_evidence"]["positive_share"],
                                       -c["private_evidence"]["respondents"], c["area"]))
        return {"release": report["release"], "target_positive_share": report["target_positive_share"],
                "min_respondents": report["min_respondents"],
                "state": ("review_required" if candidates else
                          "insufficient_evidence" if any(
                              r["state"] == "insufficient_evidence" for r in report["areas"].values())
                          else "targets_met_in_reported_cohort"),
                "candidates": candidates}

    @staticmethod
    def reported_application_funnel(db, user):
        """Lifetime explicit same-job reports; not an impression or mature cohort rate."""
        stages = ("reply", "interview", "offer", "rejected", "withdrawn")
        counts = {stage: 0 for stage in stages}
        unlinked = dict(counts)
        applied = no_followup = 0
        for row in db.execute(
                "SELECT job, GROUP_CONCAT(stage) AS stages FROM outcomes "
                "WHERE user=? GROUP BY job", (user,)):
            reported = set(row["stages"].split(","))
            if "applied" in reported:
                applied += 1
                no_followup += not any(stage in reported for stage in stages)
                target = counts
            else:
                target = unlinked
            for stage in stages:
                target[stage] += stage in reported
        return {"basis": "lifetime_candidate_reported_unique_jobs", "verified": False,
                "applications_reported": applied, "no_followup_reported": no_followup,
                "among_reported_applications": {
                    stage: {"reported_jobs": counts[stage],
                            "reported_share": round(counts[stage] / applied, 4) if applied else None,
                            "not_reported_jobs": applied - counts[stage]}
                    for stage in stages},
                "stage_reports_without_application": unlinked}

    @staticmethod
    def reported_application_cohort(db, user, as_of):
        """Fixed 30-day event window on explicitly dated, mature applications."""
        stages = ("interview", "offer")
        categories = ("within_window", "after_window", "missing_event_time",
                      "invalid_event_time", "not_reported")
        counts = {stage: dict.fromkeys(categories, 0) for stage in stages}
        mature = recent = undated = invalid = 0
        rows = db.execute(
            "SELECT o.job, a.event_at AS applied_at, "
            "i.stage AS interview_report, ie.event_at AS interview_at, "
            "f.stage AS offer_report, fe.event_at AS offer_at "
            "FROM outcomes o "
            "LEFT JOIN outcome_event_times a ON a.user=o.user AND a.job=o.job AND a.stage='applied' "
            "LEFT JOIN outcomes i ON i.user=o.user AND i.job=o.job AND i.stage='interview' "
            "LEFT JOIN outcome_event_times ie ON ie.user=i.user AND ie.job=i.job AND ie.stage=i.stage "
            "LEFT JOIN outcomes f ON f.user=o.user AND f.job=o.job AND f.stage='offer' "
            "LEFT JOIN outcome_event_times fe ON fe.user=f.user AND fe.job=f.job AND fe.stage=f.stage "
            "WHERE o.user=? AND o.stage='applied'", (user,))
        for row in rows:
            start = row["applied_at"]
            if start is None:
                undated += 1
            elif type(start) is not int or not 0 < start <= as_of:
                invalid += 1
            elif as_of - start < APPLICATION_OBSERVATION_SECONDS:
                recent += 1
            else:
                mature += 1
                for stage in stages:
                    end = row[stage + "_at"]
                    if row[stage + "_report"] is None:
                        category = "not_reported"
                    elif end is None:
                        category = "missing_event_time"
                    elif type(end) is not int or not start <= end <= as_of:
                        category = "invalid_event_time"
                    elif end - start <= APPLICATION_OBSERVATION_SECONDS:
                        category = "within_window"
                    else:
                        category = "after_window"
                    counts[stage][category] += 1
        return {"basis": "candidate_reported_application_event_window", "verified": False,
                "as_of": as_of, "window_seconds": APPLICATION_OBSERVATION_SECONDS,
                "mature_applications": mature, "recent_applications": recent,
                "undated_applications": undated, "invalid_application_times": invalid,
                "among_mature_applications": {
                    stage: {**counts[stage], "reported_within_window_share":
                            round(counts[stage]["within_window"] / mature, 4) if mature else None}
                    for stage in stages}}

    def status(self, user):
        with self.db(readonly=True) as db:
            model = db.execute("SELECT version,weights,report FROM models WHERE user=?", (user,)).fetchone()
            valid_weights = model is not None and stored_weights(model["weights"], model["version"]) is not None
            evaluation = stored_object(model["report"]) if valid_weights else None
            degraded = model is not None and (not valid_weights or evaluation is None)
            counts = {r["stage"]: r["n"] for r in db.execute(
                "SELECT stage,COUNT(*) n FROM outcomes WHERE user=? GROUP BY stage", (user,))}
            as_of = int(time.time())
            result = {"release": self.release, "model_version": model["version"] if valid_weights else None,
                    "evaluation": evaluation, "outcomes": counts,
                    "interview_timing": self.interview_timing(db, user, as_of=as_of),
                    "offer_timing": self.application_timing(db, user, "offer", as_of=as_of),
                    "reported_application_funnel": self.reported_application_funnel(db, user),
                    "reported_application_cohort": self.reported_application_cohort(db, user, as_of)}
            if degraded:
                result["model_integrity_degraded"] = True
            return result

    def health(self):
        with self.db(readonly=True) as db:
            row = db.execute("SELECT value FROM state WHERE key='last_cycle'").fetchone()
            feeds = db.execute("SELECT value FROM state WHERE key='feeds'").fetchone()
        return {"last_cycle": float(row[0]) if row else None,
                "feeds": json.loads(feeds[0]) if feeds else {}}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Feed redirects disabled")


def unique_feed_object(pairs):
    """Reject ambiguous JSON objects before any request or feed writes."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def bounded_json(raw):
    """Decode external JSON with a bounded container depth (root is depth one)."""
    try:
        data = json.loads(raw, object_pairs_hook=unique_feed_object)
    except RecursionError as exc:
        raise ValueError("JSON nesting too deep") from exc
    stack = [(data, 1)]
    while stack:
        value, depth = stack.pop()
        if isinstance(value, (dict, list)):
            if depth > MAX_JSON_DEPTH:
                raise ValueError("JSON nesting too deep")
            children = value.values() if isinstance(value, dict) else value
            stack.extend((child, depth + 1) for child in children if isinstance(child, (dict, list)))
    return data


def poll(store, feeds):
    # Commit the start before network or ranking work. A crash leaves an
    # unconfirmed attempt; success is committed with the shortlist.
    token = store.begin_automatic_attempt()
    try:
        results = {}
        for source, url in feeds.items():
            try:
                with build_opener(NoRedirect()).open(Request(url, headers={"Accept": "application/json"}),
                                                      timeout=10) as response:
                    raw = response.read(MAX_BODY + 1)
                    if len(raw) > MAX_BODY:
                        raise ValueError("Feed too large")
                    # HTTPResponse.read(amt) can return a valid JSON prefix on
                    # premature EOF instead of raising IncompleteRead. A known
                    # Content-Length leaves the unread byte count in length.
                    if response.length not in (None, 0):
                        raise ValueError("Incomplete feed response")
                results[source] = store.ingest_report(
                    source, bounded_json(raw), attempt_token=token)
            except SupersededAttempt:
                raise
            except Exception as exc:
                # Never log feed contents, URLs, or user data.
                results[source] = {"error": type(exc).__name__}
        with store.db() as db:
            store._require_automatic_attempt(db, token)
            db.execute("INSERT INTO state VALUES('feeds',?) ON CONFLICT(key) DO UPDATE "
                       "SET value=excluded.value", (dump(results),))
        store.refresh(feed_results=results, attempt_token=token)
    except Exception:
        try:
            store.fail_automatic_attempt(token)
        except Exception:
            # A DB outage may prevent recording failure; keep the original error
            # and let the durable start age into unconfirmed completion.
            pass
        raise


def configuration():
    users = json.loads(os.environ.get("RECRUITING_USERS_JSON", "{}"))
    admin = os.environ.get("RECRUITING_ADMIN_TOKEN", "")
    if not isinstance(users, dict) or not users or len(users) > 1000:
        raise ValueError("Configure candidate tokens")
    tokens = [admin] + list(users.values())
    if any(not isinstance(t, str) or len(t) < 32 or not t.isascii() or t.startswith("replace-with-") for t in tokens):
        raise ValueError("All tokens must be distinct random ASCII strings of 32+ characters")
    if len(set(tokens)) != len(tokens):
        raise ValueError("Duplicate tokens")
    for u in users:
        identifier(u)
    feeds = json.loads(os.environ.get("RECRUITING_FEEDS_JSON", "{}"))
    if not isinstance(feeds, dict) or len(feeds) > 10:
        raise ValueError("Expected at most 10 configured feeds")
    feeds = {identifier(k): https_url(v) for k, v in feeds.items()}
    return admin, users, feeds


def handler(store, admin, users, interval):
    class Handler(BaseHTTPRequestHandler):
        # StreamRequestHandler.setup applies this to the accepted socket,
        # including idle clients and incomplete headers, before dispatch.
        timeout = 10

        def log_message(self, *args):
            pass

        def reply(self, status, data):
            raw = dump(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def body(self):
            # This HTTP/1.0 handler supports only one explicit byte length.
            lengths = self.headers.get_all("Content-Length", [])
            if self.headers.get_all("Transfer-Encoding") is not None or len(lengths) != 1:
                raise ValueError("Invalid request framing")
            raw_length = lengths[0].strip(" \t")
            if not re.fullmatch(r"[0-9]+", raw_length):
                raise ValueError("Invalid request size")
            length = int(raw_length)
            if length > MAX_BODY:
                raise ValueError("Invalid request size")
            raw = self.rfile.read(length)
            if len(raw) != length:
                raise ValueError("Incomplete request body")
            data = bounded_json(raw)
            if not isinstance(data, dict):
                raise ValueError("Expected JSON object")
            return data

        def dispatch(self):
            try:
                if self.path == "/health" and self.command == "GET":
                    last = store.health()["last_cycle"]
                    now = time.time()
                    # A future cycle after a clock rollback is not proof of readiness.
                    fresh = last is not None and 0 < last <= now and now - last < 3 * interval + 120
                    return self.reply(200 if fresh else 503, {"healthy": fresh})
                token = self.headers.get("Authorization", "").removeprefix("Bearer ")
                if not self.headers.get("Authorization", "").startswith("Bearer ") or not token.isascii():
                    return self.reply(401, {"error": "Unauthorized"})
                if hmac.compare_digest(token, admin):
                    if (self.command, self.path) == ("POST", "/jobs"):
                        data = self.body()
                        return self.reply(200, {"ingested": store.ingest(data.get("source"), data.get("jobs"))})
                    if (self.command, self.path) == ("GET", "/admin/status"):
                        return self.reply(200, store.health())
                    if (self.command, self.path) == ("GET", "/admin/satisfaction"):
                        return self.reply(200, store.satisfaction_report())
                    if (self.command, self.path) == ("POST", "/admin/satisfaction-comparison"):
                        return self.reply(200, store.satisfaction_comparison(self.body()))
                    if (self.command, self.path) == ("GET", "/admin/improvement-candidates"):
                        return self.reply(200, store.improvement_candidates())
                    return self.reply(404, {"error": "Not found"})
                user = next((u for u, t in users.items() if hmac.compare_digest(token, t)), None)
                if user is None:
                    return self.reply(401, {"error": "Unauthorized"})
                route = (self.command, self.path)
                if route == ("GET", "/profile"):
                    return self.reply(200, store.get_profile(user))
                if route == ("PUT", "/profile/preferences"):
                    return self.reply(200, store.edit_profile(user, self.body()))
                if route == ("GET", "/profile/recovery"):
                    return self.reply(200, store.get_profile_recovery(user))
                if route == ("PUT", "/profile/recovery"):
                    return self.reply(200, store.edit_profile(user, self.body(), recovery=True))
                if route == ("PUT", "/profile"):
                    return self.reply(200, store.save_profile(user, self.body()))
                if route == ("DELETE", "/profile"):
                    store.delete_profile(user)
                    return self.reply(200, {"deleted": True})
                if route == ("GET", "/recommendations"):
                    return self.reply(200, store.recommendation_view(user, interval))
                if self.command == "GET" and (self.path == "/recommendations/history" or
                                               self.path.startswith("/recommendations/history?")):
                    query = parse_qs(urlsplit(self.path).query, keep_blank_values=True,
                                     strict_parsing=True, max_num_fields=2)
                    if set(query) - {"limit", "after"} or any(len(v) != 1 for v in query.values()):
                        raise ValueError("Invalid history query")
                    raw_limit = query.get("limit", ["50"])[0]
                    if not re.fullmatch(r"[0-9]{1,3}", raw_limit):
                        raise ValueError("Invalid history limit")
                    return self.reply(200, store.recommendation_history(
                        user, int(raw_limit), query.get("after", [None])[0]))
                if route == ("POST", "/feedback"):
                    return self.reply(200, store.feedback(user, self.body()))
                if route == ("GET", "/feedback/dismissed"):
                    return self.reply(200, store.dismissed_ratings(user))
                if route == ("POST", "/feedback/retract-rating"):
                    try:
                        return self.reply(200, store.retract_rating(user, self.body()))
                    except CurrentRatingConflict:
                        return self.reply(409, {"error": "Rating changed; reopen dismissed ratings"})
                if route == ("POST", "/feedback/current-rating"):
                    return self.reply(200, store.feedback(user, self.body(), current_rating=True))
                if route == ("POST", "/feedback/new-outcome"):
                    return self.reply(200, store.feedback(user, self.body(), new_outcome=True))
                if route == ("POST", "/feedback/outcome-date"):
                    return self.reply(200, store.feedback(user, self.body(), conditional_date=True))
                if route == ("POST", "/satisfaction"):
                    return self.reply(200, store.satisfaction(user, self.body()))
                if route == ("GET", "/satisfaction/preferences"):
                    return self.reply(200, store.satisfaction_preferences(user))
                if route == ("PUT", "/satisfaction/preferences"):
                    return self.reply(200, store.satisfaction_preferences(user, self.body()))
                if route == ("POST", "/satisfaction/prompt"):
                    return self.reply(200, store.satisfaction_prompt(user, self.body()))
                if route == ("POST", "/satisfaction/skip"):
                    return self.reply(200, store.skip_satisfaction(user, self.body()))
                if route == ("POST", "/satisfaction/receipt"):
                    return self.reply(200, store.satisfaction_receipt(user, self.body()))
                if route == ("GET", "/status"):
                    return self.reply(200, store.status(user))
                return self.reply(404, {"error": "Not found"})
            except ProfileEditConflict:
                self.reply(409, {"error": "Profile changed; reload preferences"})
            except CurrentRatingConflict:
                self.reply(409, {"error": "Recommendation changed; reopen shortlist"})
            except OutcomeStageConflict:
                self.reply(409, {"error": "Stage already reported; reopen history"})
            except OutcomeDateConflict:
                self.reply(409, {"error": "Outcome date changed; reopen history"})
            except HistoryMetadataConflict:
                self.reply(412, {"error": "History metadata changed; reopen history"})
            except StaleInteraction:
                self.reply(409, {"error": "Survey interaction no longer active"})
            except LookupError:
                self.reply(404, {"error": "Not found"})
            except (ValueError, TypeError, KeyError, OverflowError):
                self.reply(400, {"error": "Invalid request"})
            except TimeoutError:
                # Let BaseHTTPRequestHandler close the timed-out connection.
                # Do not attempt a second response on the same socket.
                raise
            except Exception as exc:
                print("request failed:", type(exc).__name__, flush=True)
                self.reply(500, {"error": "Internal error"})

        do_GET = do_POST = do_PUT = do_DELETE = dispatch
    return Handler


def main():
    admin, users, feeds = configuration()
    interval = max(60, min(3600, int(os.environ.get("RECRUITING_INTERVAL", "300"))))
    store = Store(os.environ.get("RECRUITING_DB", "./data/recruiting.sqlite3"),
                  os.environ.get("RECRUITING_RELEASE", "development"))
    stop = threading.Event()
    def worker():
        while not stop.is_set():
            try:
                poll(store, feeds)
            except Exception as exc:
                print("cycle failed:", type(exc).__name__, flush=True)
            stop.wait(interval)
    server = ThreadingHTTPServer((os.environ.get("RECRUITING_HOST", "127.0.0.1"),
                                  int(os.environ.get("RECRUITING_PORT", "8765"))),
                                 handler(store, admin, users, interval))
    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        server.serve_forever()
    finally:
        stop.set()
        server.server_close()
        thread.join(timeout=15)


if __name__ == "__main__":
    main()
