"""Candidate-initiated, read-only current shortlist with freshness provenance."""
import argparse
import getpass
import os
import unicodedata
from datetime import datetime, timezone
from urllib.parse import urlsplit

from history_client import safe_text
from survey_client import CandidateAPI


def freshness_label(rec, lang):
    ru = lang == "ru"
    if "source_freshness" not in rec:
        return "Актуальность неизвестна (старый API)" if ru else "Freshness unknown (legacy API)"
    value = rec["source_freshness"]
    if not isinstance(value, dict) or value.get("independently_verified") is not False:
        raise ValueError("Invalid freshness provenance")
    basis, stamp = value.get("basis"), value.get("timestamp")
    if (basis not in ("source_reported_observation", "receipt_only") or
            type(stamp) not in (int, float) or not 0 < stamp <= 253402300799 or
            (basis == "source_reported_observation" and type(stamp) is not int)):
        raise ValueError("Invalid freshness timestamp or basis")
    date = datetime.fromtimestamp(int(stamp), timezone.utc).isoformat()
    if basis == "source_reported_observation":
        label = "Наблюдение по данным источника" if ru else "Source-reported observation"
    else:
        label = "Только получение данных" if ru else "Receipt only"
    return f"{label}: {date}"


def display_url(value):
    # Never rewrite or open a source URL; omit malformed or unsafe terminal text.
    if (not isinstance(value, str) or not 0 < len(value) <= 2000 or
            any(c.isspace() or not c.isprintable() or unicodedata.category(c).startswith("C")
                for c in value)):
        return None
    try:
        p = urlsplit(value)
        if p.scheme == "https" and p.hostname and p.username is None and p.password is None:
            return value
    except ValueError:
        pass
    return None


def run_shortlist(api, lang="ru", show=print):
    ru = lang == "ru"
    payload = api.request("GET", "/recommendations")
    items = payload.get("recommendations")
    if not isinstance(items, list) or len(items) > 30:
        raise ValueError("Invalid shortlist")
    # Validate the complete response before displaying any recommendations.
    lines = []
    for i, rec in enumerate(items, 1):
        if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
            raise ValueError("Invalid shortlist item")
        job = rec["job"]
        lines.append(f"{i}. {safe_text(job.get('title'))} / {safe_text(job.get('company'))}")
        lines.append(freshness_label(rec, lang))
        link = display_url(job.get("url"))
        if link:
            lines.append(("Ссылка источника: " if ru else "Source link: ") + link)
    show("Текущие рекомендации; открытость вакансий независимо не проверена." if ru else
         "Current recommendations; vacancy availability is not independently verified.")
    if not lines:
        show("Пока нет рекомендаций." if ru else "No current recommendations.")
    for line in lines:
        show(line)


def main():
    parser = argparse.ArgumentParser(description="Read-only candidate shortlist")
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        run_shortlist(CandidateAPI(args.origin, token), args.lang)
    except (Exception, KeyboardInterrupt) as exc:
        print("Shortlist interrupted:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
