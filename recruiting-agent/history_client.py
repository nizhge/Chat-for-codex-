"""Candidate-initiated history and outcome reporting; no applications or polling."""
import argparse
import getpass
import hashlib
import os
import re
import unicodedata
from datetime import datetime, timezone
from urllib.error import HTTPError

from survey_client import CandidateAPI

STAGES = ("applied", "reply", "interview", "offer", "rejected", "withdrawn")
STAGES_RU = ("Отклик", "Ответ", "Интервью", "Оффер", "Отказ", "Отозван отклик")
KIND = "historical_selections_not_current_vacancies"


class HistoryTraversalError(ValueError):
    pass


class HistoryTraversal:
    """Bounded, in-memory identity set for one explicit history traversal."""
    MAX_ITEMS = 10_000

    def __init__(self):
        self._ids = set()
        self._jobs = set()

    def accept(self, items):
        ids = {item["recommendation_id"] for item in items}
        jobs = {item["source_job_id"] for item in items if "source_job_id" in item}
        if (self._ids & ids or self._jobs & jobs
                or len(self._ids) + len(ids) > self.MAX_ITEMS):
            raise HistoryTraversalError("History traversal changed or exceeded its bound")
        self._ids.update(ids)
        self._jobs.update(jobs)


def safe_text(value):
    """Source metadata is untrusted terminal text, never instructions or links."""
    if not isinstance(value, str) or not value:
        return "—"
    return "".join(c if not unicodedata.category(c).startswith("C")
                   and c.isprintable() else " " for c in value[:200])


def history_reference(item, *, compact=False):
    """Source identity, or a bounded display-only reference for legacy rows."""
    if "source_job_id" not in item:
        # Keep the internal recommendation/cursor ID out of displayed messages.
        return "rec-" + hashlib.sha256(item["recommendation_id"].encode("ascii")).hexdigest()[:16]
    key = item["source_job_id"]
    if compact and len(key) > 24:
        # Stable bounded visual hint; the selected view shows the exact ID.
        return key[:10] + "…" + hashlib.sha256(key.encode("ascii")).hexdigest()[:12]
    return key


def history_identity_line(item, lang):
    ru = lang == "ru"
    if "source_job_id" in item:
        label = "ID вакансии в источнике" if ru else "Source job ID"
    else:
        label = "Метка рекомендации" if ru else "Recommendation ref"
    identity = label + ": " + history_reference(item)
    selection = history_selection_line(item, lang)
    warning = history_identity_warning(item, lang)
    return identity + ("\n" + selection if selection else "") + ("\n" + warning if warning else "")


def history_identity_warning(item, lang):
    if not item.get("source_identity_ambiguous"):
        return ""
    return ("Менялись название или компания; этапы сгруппированы по ID источника, не по отдельной вакансии."
            if lang == "ru" else
            "Title or company changed; stages are grouped by source ID, not individual opening.")


def history_selection_line(item, lang):
    """Recorded ranking time, not an impression, application or availability."""
    if "selected_at" not in item:
        return ""
    stamp = datetime.fromtimestamp(int(item["selected_at"]), timezone.utc).isoformat(timespec="seconds")
    ru = lang == "ru"
    if item["selection_time_basis"] == "snapshot_creation":
        label = "Создание снимка (UTC)" if ru else "Snapshot creation (UTC)"
    elif item.get("selection_time_provenance") == "ranking_selection":
        label = ("Последнее включение в подборку (UTC; не просмотр)" if ru else
                 "Last shortlist inclusion (UTC; not a view)")
    else:
        # Old attribution rows may have been backfilled from snapshot creation.
        label = ("Записанное время рекомендации (UTC; возможно создание снимка)" if ru else
                 "Recorded recommendation time (UTC; may be snapshot creation)")
    return label + ": " + stamp


def page(api, cursor=None):
    if cursor is not None and (not isinstance(cursor, str) or
                               not re.fullmatch(r"[0-9a-f]{64}", cursor)):
        raise ValueError("Invalid history cursor")
    path = "/recommendations/history?limit=10"
    if cursor is not None:
        path += "&after=" + cursor
    result = api.request("GET", path)
    if not isinstance(result, dict) or "history" not in result or "next_cursor" not in result:
        raise ValueError("Invalid history page")
    items, next_cursor = result["history"], result["next_cursor"]
    if (result.get("kind") != KIND or not isinstance(items, list) or len(items) > 10
            or (next_cursor is not None and (not isinstance(next_cursor, str)
                or not re.fullmatch(r"[0-9a-f]{64}", next_cursor)))):
        raise ValueError("Invalid history page")
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("recommendation_id"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["recommendation_id"])
                or not isinstance(item.get("reported_outcomes"), list)
                or any(stage not in STAGES for stage in item["reported_outcomes"])
                or item.get("metadata_basis") not in (
                    "recommendation_snapshot", "latest_source_record_not_historical", "unavailable")):
            raise ValueError("Invalid history item")
        if "history_metadata_token" in item and (
                not isinstance(item["history_metadata_token"], str) or
                not re.fullmatch(r"[0-9a-f]{64}", item["history_metadata_token"])):
            raise ValueError("Invalid history metadata token")
        if "source_job_id" in item and (not isinstance(item["source_job_id"], str)
                or not re.fullmatch(r"[a-zA-Z0-9_.-]{1,100}:[a-zA-Z0-9_.-]{1,100}",
                                    item["source_job_id"])):
            raise ValueError("Invalid source job identity")
        if "source_identity_ambiguous" in item and type(item["source_identity_ambiguous"]) is not bool:
            raise ValueError("Invalid source identity ambiguity")
        if "selected_at" in item or "selection_time_basis" in item:
            stamp = item.get("selected_at")
            if (type(stamp) not in (int, float) or not 0 < stamp <= 253402300799
                    or item.get("selection_time_basis") not in ("last_selection", "snapshot_creation")):
                raise ValueError("Invalid history selection time")
        if "selection_time_provenance" in item:
            provenance = item["selection_time_provenance"]
            basis = item.get("selection_time_basis")
            if ("selected_at" not in item
                    or provenance not in ("ranking_selection", "snapshot_creation", "unknown")
                    or (provenance == "snapshot_creation") != (basis == "snapshot_creation")):
                raise ValueError("Invalid history selection provenance")
        if "outcome_event_times" in item:
            dates = item["outcome_event_times"]
            if (not isinstance(dates, dict) or set(dates) != set(item["reported_outcomes"])
                    or any(v is not None and (type(v) is not int or not 0 < v <= 253402300799)
                           for v in dates.values())):
                raise ValueError("Invalid outcome event times")
        if "outcome_date_versions" in item:
            versions = item["outcome_date_versions"]
            if ("outcome_event_times" not in item or not isinstance(versions, dict)
                    or set(versions) != set(item["reported_outcomes"])
                    or any(not isinstance(v, str) or not re.fullmatch(r"[0-9a-f]{64}", v)
                           for v in versions.values())):
                raise ValueError("Invalid outcome date versions")
    ids = {item["recommendation_id"] for item in items}
    if len(ids) != len(items):
        raise ValueError("Duplicate history item")
    jobs = [item["source_job_id"] for item in items if "source_job_id" in item]
    if len(set(jobs)) != len(jobs):
        raise ValueError("Duplicate history job")
    if cursor is not None and cursor in ids:
        raise ValueError("History page repeats its cursor")
    if any(len(set(item["reported_outcomes"])) != len(item["reported_outcomes"])
           for item in items):
        raise ValueError("Duplicate history stage")
    if next_cursor is not None and (not items or next_cursor != items[-1]["recommendation_id"]
                                    or next_cursor == cursor):
        raise ValueError("Invalid history continuation")
    return items, next_cursor


def telegram_history_page(api, cursor=None, *, include_items=False):
    """One validated page; the continuation stays in the authorized session."""
    items, next_cursor = page(api, cursor)

    def short(value):
        text = safe_text(value)
        return text if len(text) <= 32 else text[:31] + "…"

    reports = {}
    for lang in ("ru", "en"):
        ru = lang == "ru"
        labels = dict(zip(STAGES, STAGES_RU if ru else STAGES))
        lines = ["История рекомендаций (до 10 на странице). Не список открытых вакансий."
                 if ru else "Recommendation history (up to 10 per page). Not a list of open vacancies.",
                 "Этапы со слов кандидата; даты в UTC." if ru else
                 "Candidate-reported stages; dates in UTC."]
        if not items:
            lines.append("История пуста." if ru else "No historical recommendations.")
        for i, item in enumerate(items, 1):
            marker = "" if item["metadata_basis"] == "recommendation_snapshot" else "*"
            if item.get("source_identity_ambiguous"):
                marker += "!"
            lines.append(f"{i}. {short(item.get('title'))} / {short(item.get('company'))}{marker}"
                         f" | Ref: {history_reference(item, compact=True)}")
            dates = item.get("outcome_event_times", {})
            stages = []
            for stage in STAGES:
                if stage not in item["reported_outcomes"]:
                    continue
                stamp = dates.get(stage)
                date = (datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                        if stamp is not None else ("неизвестно" if ru else "unknown"))
                stages.append(f"{labels[stage]}: {date}")
            lines.append("; ".join(stages) or ("Нет отмеченных этапов." if ru else
                                               "No reported stages."))
        if any(item["metadata_basis"] != "recommendation_snapshot" for item in items):
            lines.append("* Метаданные не исторические." if ru else "* Not historical metadata.")
        if any(item.get("source_identity_ambiguous") for item in items):
            lines.append("! " + history_identity_warning({"source_identity_ambiguous": True}, lang))
        if next_cursor is not None:
            lines.append("Есть более ранние записи." if ru else "More historical records exist.")
        if cursor is not None:
            lines.append("К началу: /agent_matches history." if ru else
                         "Back to the start: /agent_matches history.")
        lines.append("Исправить дату: выберите соответствующую кнопку." if ru else
                     "To correct a date, choose its correction button.")
        report = "\n".join(lines)
        if len(report.encode("utf-16-le")) // 2 > 4096:
            raise ValueError("History exceeds Telegram limit")
        reports[lang] = report
    return (reports, next_cursor, items) if include_items else (reports, next_cursor)


def telegram_history_reports(api):
    """Backward-compatible first-page report without continuation."""
    return telegram_history_page(api)[0]


def event_timestamp(value):
    """Only a deliberate, timezone-aware event time; never infer from receipt."""
    if not value:
        return None
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])", value):
        raise ValueError("Specify date, time and UTC offset")
    stamp = int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp())
    if not 0 < stamp <= int(datetime.now(timezone.utc).timestamp()):
        raise ValueError("Event must be in the past")
    return stamp


def run_history(api, lang="ru", ask=input, show=print):
    """Browse history and explicitly report a stage or correct its date."""
    ru = lang == "ru"
    labels = dict(zip(STAGES, STAGES_RU if ru else STAGES))
    cursor = None
    traversal = HistoryTraversal()
    show("История рекомендаций — не список актуальных вакансий." if ru else
         "Recommendation history — not a list of current vacancies.")
    while True:
        try:
            items, next_cursor = page(api, cursor)
            traversal.accept(items)
        except HistoryTraversalError:
            show("История изменилась или превышен предел просмотра. Откройте её заново." if ru else
                 "History changed or browsing limit reached. Reopen history.")
            return
        except HTTPError as exc:
            if cursor is not None and exc.code == 404:
                show("История изменилась. Откройте её заново." if ru else
                     "History changed. Reopen it from the first page.")
                return
            raise
        if not items:
            show("История пуста." if ru else "No historical recommendations.")
            return
        for index, item in enumerate(items, 1):
            basis = item["metadata_basis"]
            marker = "" if basis == "recommendation_snapshot" else (
                " [метаданные не исторические]" if ru else " [not historical metadata]")
            if item.get("source_identity_ambiguous"):
                marker += " [!]"
            reported = ", ".join(labels[s] for s in item["reported_outcomes"]) or "—"
            show(f"{index}. {safe_text(item.get('title'))} / {safe_text(item.get('company'))}"
                 f"{marker} | {reported} | Ref: {history_reference(item)}")
        if any(item.get("source_identity_ambiguous") for item in items):
            show("! " + history_identity_warning({"source_identity_ambiguous": True}, lang))
        choice = ask("Номер вакансии, n — далее, q — выход: " if ru else
                     "Job number, n next, q quit: ").strip().lower()
        if choice == "n" and next_cursor is not None:
            cursor = next_cursor
            continue
        if choice not in tuple(str(i) for i in range(1, len(items) + 1)):
            return
        item = items[int(choice) - 1]
        break
    # Repeat the selected identity before the candidate chooses any mutation.
    show(f"{safe_text(item.get('title'))} / {safe_text(item.get('company'))}")
    for line in history_identity_line(item, lang).splitlines():
        show(line)
    stages = [s for s in STAGES if s not in item["reported_outcomes"]]
    dates = item.get("outcome_event_times", {})
    existing = [s for s in STAGES if s in dates]
    if not stages and not existing:
        show("Все этапы уже отмечены." if ru else "All stages already reported.")
        return
    for index, stage in enumerate(stages, 1):
        show(f"{index}. {labels[stage]}")
    if existing:
        show("c. Исправить, указать или удалить дату ранее отмеченного этапа" if ru else
             "c. Correct, add or clear the date of a reported stage")
    choice = ask("Новый этап, c — дата, q — выход: " if ru else
                 "New stage, c correct date, q quit: ").strip().lower()
    correcting = choice == "c" and bool(existing)
    if correcting:
        for index, stage in enumerate(existing, 1):
            date = dates[stage]
            shown = (datetime.fromtimestamp(date, timezone.utc).isoformat()
                     if date is not None else ("неизвестно" if ru else "unknown"))
            show(f"{index}. {labels[stage]} | {shown}")
        choice = ask("Этап для исправления даты: " if ru else
                     "Stage to correct: ").strip().lower()
        if choice not in tuple(str(i) for i in range(1, len(existing) + 1)):
            return
        stage = existing[int(choice) - 1]
    else:
        if choice not in tuple(str(i) for i in range(1, len(stages) + 1)):
            return
        stage = stages[int(choice) - 1]
    if correcting:
        value = ask("Фактическое время с UTC-смещением, unknown — удалить дату, Enter — отмена: " if ru else
                    "Actual event time with UTC offset, unknown to clear date, Enter to cancel: ").strip()
        if not value:
            return
    else:
        value = ask("Время события (2026-01-01T12:00+03:00), Enter если неизвестно: " if ru else
                    "Event time (2026-01-01T12:00+03:00), Enter if unknown: ").strip()
    try:
        stamp = None if correcting and value == "unknown" else event_timestamp(value)
    except (ValueError, OverflowError):
        show("Некорректное время. Ничего не отправлено." if ru else
             "Invalid event time. Nothing was sent.")
        return
    if correcting:
        if stamp == dates[stage]:
            show("Дата не изменилась." if ru else "Date unchanged.")
            return
        if stamp is None:
            show(f"{labels[stage]} | {datetime.fromtimestamp(dates[stage], timezone.utc).isoformat()} → "
                 + ("неизвестно (этап сохранится)" if ru else "unknown (stage retained)"))
            confirm = ask("Подтвердить удаление только даты? [y/N] " if ru else
                          "Confirm clearing the date only? [y/N] ")
        else:
            show(f"{labels[stage]} | {datetime.fromtimestamp(stamp, timezone.utc).isoformat()}")
            confirm = ask("Подтвердить исправление даты? [y/N] " if ru else
                          "Confirm corrected date? [y/N] ")
    else:
        confirm = ask("Подтвердить этап? [y/N] " if ru else "Confirm this stage? [y/N] ")
    if confirm.strip().lower() != "y":
        return
    data = {"recommendation_id": item["recommendation_id"], "outcome": stage}
    if "history_metadata_token" in item:
        data["expected_history_metadata"] = item["history_metadata_token"]
    if correcting or stamp is not None:
        data["outcome_at"] = stamp
    route = "/feedback/new-outcome"
    if correcting:
        data["expected_outcome_at"] = dates[stage]
        if "outcome_date_versions" in item:
            data["expected_outcome_version"] = item["outcome_date_versions"][stage]
        route = "/feedback/outcome-date"
    try:
        result = api.request("POST", route, data)
        if result.get("accepted") is not True:
            raise ValueError("Unconfirmed outcome")
    except Exception as exc:
        if isinstance(exc, HTTPError) and exc.code == 412:
            show("Метаданные изменились. Откройте историю заново." if ru else
                 "History metadata changed. Reopen history.")
            return
        if not correcting and isinstance(exc, HTTPError) and exc.code == 409:
            show("Этап уже отмечен. Откройте историю заново." if ru else
                 "Stage already reported. Reopen history before editing.")
            return
        if correcting and isinstance(exc, HTTPError) and exc.code == 409:
            show("Дата изменилась. Откройте историю заново." if ru else
                 "Date changed. Reopen history before editing.")
            return
        show("Сохранение не подтверждено. Повторной отправки не было. Проверьте историю." if ru else
             "Save unconfirmed. No write was retried. Reopen history to check.")
        return
    if correcting and stamp is None:
        show("Дата удалена; этап сохранён." if ru else "Date cleared; stage retained.")
    elif correcting:
        show("Дата сохранена (со слов кандидата)." if ru else "Date saved (candidate-reported).")
    else:
        show("Этап сохранён (со слов кандидата)." if ru else "Stage saved (candidate-reported).")


def main():
    parser = argparse.ArgumentParser(description="Candidate recommendation history")
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        run_history(CandidateAPI(args.origin, token), args.lang)
    except (Exception, KeyboardInterrupt) as exc:
        print("History interrupted:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
