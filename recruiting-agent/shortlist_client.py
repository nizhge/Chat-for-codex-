"""Candidate-initiated shortlist with optional explicit relevance feedback."""
import argparse
import getpass
import os
import re
import unicodedata
from datetime import datetime, timezone
from urllib.parse import urlsplit
from urllib.error import HTTPError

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


def match_labels(rec, lang):
    """Render stored matching evidence, not a probability or verified qualification."""
    ru = lang == "ru"
    if "match_explanation" not in rec:
        return ["Причина подбора неизвестна (старый API)" if ru else
                "Match explanation unavailable (legacy API)"]
    e = rec["match_explanation"]
    if not isinstance(e, dict) or e.get("score_kind") != "heuristic_relevance_not_probability":
        raise ValueError("Invalid matching evidence")
    roles, matched, listed = (e.get(k) for k in
                              ("matched_role_phrases", "matched_skill_count", "listed_skill_count"))
    if (not isinstance(roles, list) or len(roles) > 50 or
            any(not isinstance(role, str) or not 0 < len(role) <= 200 for role in roles) or
            type(matched) is not int or type(listed) is not int or not 0 <= matched <= listed <= 50):
        raise ValueError("Invalid matching evidence")
    if roles:
        role_text = ", ".join(safe_text(role) for role in roles[:5])
        if len(roles) > 5:
            role_text += f" (+{len(roles)-5})"
        role_line = ("Совпадение ролей: " if ru else "Matched roles: ") + role_text
    else:
        role_line = "Совпадение только по навыкам" if ru else "Skill-only match"
    if listed:
        skill_line = (f"Указанные в вакансии навыки: {matched}/{listed} совпадают с профилем" if ru else
                      f"Source-listed skills: {matched}/{listed} match your profile")
    else:
        skill_line = "Источник не указал навыки" if ru else "Source did not list skills"
    lines = [role_line, skill_line]
    if "distinct_skill_scoring" in e:
        counts = e["distinct_skill_scoring"]
        if not isinstance(counts, dict):
            raise ValueError("Invalid distinct skill evidence")
        dm, dl = counts.get("matched"), counts.get("listed")
        if (type(dm) is not int or type(dl) is not int or
                not 0 <= dm <= dl <= listed or dm > matched or dl == 0 or
                listed - matched < dl - dm):
            raise ValueError("Invalid distinct skill evidence")
        lines.append((f"Для оценки: {dm}/{dl} уникальных навыков" if ru else
                      f"Scoring: {dm}/{dl} distinct skills (equivalent spellings counted once)"))
    return lines


def skill_detail_labels(rec, lang):
    """Show the stored skill partition, never infer missing qualifications."""
    keys = ("matched_skills", "missing_or_unlisted_skills")
    if "match_explanation" not in rec or not any(k in rec for k in keys):
        return []  # Legacy or count-only response; do not invent skill names.

    def checked(value):
        if (not isinstance(value, list) or len(value) > 50 or
                any(not isinstance(s, str) or not s.strip() or len(s) > 300 for s in value) or
                len(set(value)) != len(value)):
            raise ValueError("Invalid skill evidence")
        return value

    matched, unlisted = (checked(rec.get(k)) for k in keys)
    source = checked(rec["job"].get("skills"))
    e = rec["match_explanation"]  # Validated by match_labels before this function.
    if (set(matched).intersection(unlisted) or set(matched + unlisted) != set(source) or
            len(matched) != e["matched_skill_count"] or len(source) != e["listed_skill_count"]):
        raise ValueError("Inconsistent skill evidence")
    ru = lang == "ru"
    labels = []
    for values, prefix in (
            (matched, "Совпадают с профилем: " if ru else "In your profile: "),
            (unlisted, "Не указаны в профиле: " if ru else "Not listed in your profile: ")):
        if values:
            detail = ", ".join(safe_text(s) for s in values[:5])
            if len(values) > 5:
                detail += f" (+{len(values)-5})"
            labels.append(prefix + detail)
    return labels


def work_labels(job, lang):
    """Describe source metadata; never infer eligibility from a location label."""
    ru = lang == "ru"
    mode = job.get("mode", "any")
    modes = {"remote": ("удалённо", "remote"), "hybrid": ("гибрид", "hybrid"),
             "onsite": ("на месте", "onsite"), "any": ("не указан", "not specified")}
    if not isinstance(mode, str) or mode not in modes:
        raise ValueError("Invalid work mode")
    location = job.get("location", "unknown")
    if not isinstance(location, str) or not location.strip() or len(location) > 600:
        raise ValueError("Invalid source location")
    lines = [("Формат по данным источника: " if ru else "Source work mode: ") +
             modes[mode][0 if ru else 1]]
    if location != "unknown":
        lines.append(("Локация по данным источника: " if ru else "Source location label: ") +
                     safe_text(location))
    if "remote_locations" in job:
        allowed = job["remote_locations"]
        if (mode != "remote" or not isinstance(allowed, list) or not 1 <= len(allowed) <= 50 or
                any(not isinstance(s, str) or not s.strip() or len(s) > 300 for s in allowed) or
                len(set(allowed)) != len(allowed)):
            raise ValueError("Invalid remote location evidence")
        detail = ", ".join(safe_text(s) for s in allowed[:5])
        if len(allowed) > 5:
            detail += f" (+{len(allowed)-5})"
        lines.append(("Удалённая работа: разрешённые локации по данным источника: " if ru else
                      "Remote locations listed by source: ") + detail)
    elif mode == "remote":
        lines.append("Географические ограничения удалённой работы неизвестны." if ru else
                     "Remote geographic restrictions unknown; not worldwide eligibility.")
    return lines


def display_url(value):
    # Never rewrite or open a source URL; omit malformed or unsafe terminal text.
    if (not isinstance(value, str) or not 0 < len(value) <= 2000 or
            any(c.isspace() or not c.isprintable() or unicodedata.category(c).startswith("C")
                for c in value)):
        return None
    try:
        p = urlsplit(value)
        # urlsplit is a parser, not a validator; accessing port rejects invalid
        # ports. Ambiguous authority escapes and backslashes are not portable.
        if (p.scheme != "https" or not p.hostname or p.username is not None
                or p.password is not None or "\\" in value or "%" in p.netloc
                or p.netloc.endswith(":") or p.port == 0):
            return None
        if ("[" in p.netloc or "]" in p.netloc) and not re.fullmatch(
                r"\[[^\[\]]+\](?::[0-9]+)?", p.netloc):
            return None
        # urlsplit also accepts empty DNS labels and invalid hostname syntax.
        # Check IDNA label lengths and syntax without resolving or rewriting
        # the source; bracketed literals were checked above by urlsplit.
        if not p.netloc.startswith("["):
            host = p.hostname.encode("idna").decode("ascii").removesuffix(".")
            if len(host) > 253 or not all(
                    re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?", label)
                    for label in host.split(".")):
                return None
        return value
    except (ValueError, UnicodeError):
        return None


REASONS = (
    ("wrong_role", "Не та должность", "Wrong role"),
    ("wrong_location", "Не та локация", "Wrong location"),
    ("wrong_skills", "Не те навыки", "Wrong skills"),
    ("closed", "Вакансия закрыта", "Closed vacancy"),
    ("other", "Другое", "Other"),
)


def rate_one(api, items, lang, ask, show):
    """One explicit rating of the displayed snapshot, with no automatic retry."""
    ru = lang == "ru"
    choice = ask("Номер вакансии, Enter — выход: " if ru else
                 "Job number to rate, Enter to exit: ").strip()
    if choice not in {str(i) for i in range(1, len(items) + 1)}:
        return
    item = items[int(choice) - 1]
    value = ask("1 — подходит, 0 — не подходит, Enter — отмена: " if ru else
                "1 relevant, 0 not relevant, Enter to cancel: ").strip()
    if value not in ("0", "1"):
        return
    data = {"recommendation_id": item["recommendation_id"], "rating": int(value),
            "expected_rating_version": item["rating_version"]}
    if value == "0":
        for i, (_, label_ru, label_en) in enumerate(REASONS, 1):
            show(f"{i}. {label_ru if ru else label_en}")
        reason = ask("Причина, Enter — без причины: " if ru else
                     "Optional reason, Enter for none: ").strip()
        if reason:
            if reason not in {str(i) for i in range(1, len(REASONS) + 1)}:
                return
            data["reason"] = REASONS[int(reason) - 1][0]
    job = item["job"]
    show(f"{safe_text(job.get('title'))} / {safe_text(job.get('company'))}")
    if value == "0":
        show("Отрицательная оценка может скрыть эту версию вакансии для вас." if ru else
             "A negative rating may hide this version of the vacancy for you.")
    if ask("Сохранить оценку? [y/N] " if ru else "Save rating? [y/N] ").strip().lower() != "y":
        return
    try:
        result = api.request("POST", "/feedback/current-rating", data)
        if result.get("accepted") is not True:
            raise ValueError("Unconfirmed rating")
    except HTTPError as exc:
        if exc.code == 409:
            show("Рекомендация изменилась. Откройте список заново." if ru else
                 "Recommendation changed. Reopen the shortlist.")
        else:
            show("Сохранение не подтверждено. Повторной отправки не было." if ru else
                 "Save unconfirmed. No write was retried.")
        return
    except (Exception, KeyboardInterrupt):
        show("Сохранение не подтверждено. Повторной отправки не было." if ru else
             "Save unconfirmed. No write was retried.")
        return
    show("Оценка сохранена." if ru else "Rating saved.")


def cycle_labels(cycle, state, lang):
    """Report evaluation and feed-request evidence, not market coverage."""
    ru = lang == "ru"
    if cycle is None:
        if state in ("ready", "no_current_matches"):
            return ["Время последнего подбора неизвестно." if ru else
                    "Last matching cycle time unknown."]
        return []
    if (not isinstance(cycle, dict) or set(cycle) != {"evaluated_at", "freshness", "feed_status"}
            or state not in ("ready", "no_current_matches")
            or type(cycle["evaluated_at"]) is not int
            or not 0 < cycle["evaluated_at"] <= 253402300799
            or cycle["freshness"] not in ("recent", "stale")
            or cycle["feed_status"] not in ("unknown", "no_configured_feeds",
                "all_failed", "partial_failure", "all_requests_succeeded")):
        raise ValueError("Invalid matching cycle evidence")
    stamp = datetime.fromtimestamp(cycle["evaluated_at"], timezone.utc).isoformat()
    labels = [("Последний завершённый подбор: " if ru else "Last completed matching cycle: ") + stamp]
    if cycle["freshness"] == "stale":
        labels.append("Подбор давно не обновлялся; проверьте позже." if ru else
                      "Matching cycle is stale; check again later.")
    messages = {
        "unknown": ("Состояние источников неизвестно.", "Feed request status unknown."),
        "no_configured_feeds": ("В этом цикле нет настроенных автоматических источников.",
                                "No configured automatic feeds in this cycle."),
        "all_failed": ("Все запросы к настроенным источникам завершились ошибкой; подбор может быть неполным.",
                       "All configured feed requests failed; matching may be incomplete."),
        "partial_failure": ("Часть запросов к источникам завершилась ошибкой; подбор может быть неполным.",
                            "Some configured feed requests failed; matching may be incomplete."),
        "all_requests_succeeded": ("Запросы к настроенным источникам успешны; полнота и актуальность рынка не подтверждены.",
                                   "Configured feed requests succeeded; market coverage and freshness are not verified."),
    }
    labels.append(messages[cycle["feed_status"]][0 if ru else 1])
    return labels


def attempt_labels(attempt, state, lang):
    if attempt is None:
        return []
    if (not isinstance(attempt, dict) or set(attempt) != {"started_at", "state"}
            or state not in ("ready", "awaiting_refresh", "no_current_matches")
            or type(attempt["started_at"]) is not int
            or not 0 < attempt["started_at"] <= 253402300799
            or attempt["state"] not in ("running", "failed", "completion_unconfirmed", "completed")):
        raise ValueError("Invalid automatic matching attempt")
    messages = {
        "running": ("Автоматический подбор начат; завершение пока не подтверждено.",
                    "Automatic matching started; completion is not yet confirmed."),
        "failed": ("Последняя автоматическая попытка подбора завершилась ошибкой. Проверьте позже.",
                   "The latest automatic matching attempt failed. Check again later."),
        "completion_unconfirmed": ("Завершение последней автоматической попытки давно не подтверждено. Проверьте позже.",
                                   "The latest automatic matching attempt has no confirmed completion for an extended period. Check again later."),
    }
    return [messages[attempt["state"]][0 if lang == "ru" else 1]] if attempt["state"] in messages else []


def integrity_labels(payload, state, lang):
    """Optional additive evidence; do not expose raw records or imply no matches."""
    if "profile_integrity_degraded" in payload:
        if (payload["profile_integrity_degraded"] is not True or state != "awaiting_refresh"
                or "shortlist_invalid_records" in payload or "source_integrity_degraded" in payload):
            raise ValueError("Invalid profile integrity evidence")
        return ["Подбор недоступен: повреждены сохранённые настройки профиля. Требуется восстановление." if lang == "ru" else
                "Matching unavailable: stored profile preferences are damaged. Recovery required."]
    count = payload.get("shortlist_invalid_records")
    if "shortlist_invalid_records" in payload and (
            type(count) is not int or not 1 <= count <= 30 or
            state not in ("ready", "awaiting_refresh", "no_current_matches")):
        raise ValueError("Invalid shortlist integrity evidence")
    source = "source_integrity_degraded" in payload
    if source and (payload["source_integrity_degraded"] is not True or
                   state not in ("ready", "no_current_matches")):
        raise ValueError("Invalid source integrity evidence")
    # Keep one bounded warning when both kinds of degradation occur.
    if source:
        if count is not None:
            return [f"Подборка неполная: источник и {count} записей. Проверьте позже." if lang == "ru" else
                    f"Shortlist incomplete: source and {count} records. Check again later."]
        return ["Подборка неполная: повреждены данные источника. Проверьте позже." if lang == "ru" else
                "Shortlist incomplete: invalid source data. Check again later."]
    if count is None:
        return []
    return [f"Подборка неполная: повреждённых записей {count}. Проверьте позже." if lang == "ru" else
            f"Shortlist incomplete: {count} invalid records. Check again later."]


def run_shortlist(api, lang="ru", show=print, *, feedback=False, ask=input):
    ru = lang == "ru"
    payload = api.request("GET", "/recommendations")
    items = payload.get("recommendations")
    if not isinstance(items, list) or len(items) > 30:
        raise ValueError("Invalid shortlist")
    state = payload.get("matching_state")
    if "matching_state" in payload:
        if (not isinstance(state, str) or state not in (
                "ready", "profile_required", "paused", "awaiting_refresh", "no_current_matches")
                or (state == "ready") != bool(items)):
            raise ValueError("Invalid shortlist readiness")
    cycle_lines = cycle_labels(payload['matching_cycle'], state, lang) if 'matching_cycle' in payload else []
    attempt = payload.get("automatic_matching_attempt")
    attempt_lines = attempt_labels(attempt, state, lang)
    integrity_lines = integrity_labels(payload, state, lang)
    # Validate the complete response before displaying any recommendations.
    lines = []
    ids = set()
    for i, rec in enumerate(items, 1):
        if not isinstance(rec, dict) or not isinstance(rec.get("job"), dict):
            raise ValueError("Invalid shortlist item")
        if feedback:
            rec_id = rec.get("recommendation_id")
            if (not isinstance(rec_id, str) or not re.fullmatch(r"[0-9a-f]{64}", rec_id)
                    or rec_id in ids):
                raise ValueError("Invalid or duplicate recommendation ID")
            ids.add(rec_id)
            version = rec.get("rating_version")
            if ("rating_version" not in rec or (version is not None and
                    (not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version)))):
                raise ValueError("Missing or invalid rating version")
        job = rec["job"]
        lines.append(f"{i}. {safe_text(job.get('title'))} / {safe_text(job.get('company'))}")
        lines.extend(work_labels(job, lang))
        lines.append(freshness_label(rec, lang))
        lines.extend(match_labels(rec, lang))
        lines.extend(skill_detail_labels(rec, lang))
        link = display_url(job.get("url"))
        if link:
            lines.append(("Ссылка источника: " if ru else "Source link: ") + link)
        else:
            lines.append("Ссылка источника недоступна." if ru else "Source link unavailable.")
    show("Текущие рекомендации; открытость вакансий независимо не проверена." if ru else
         "Current recommendations; vacancy availability is not independently verified.")
    for line in cycle_lines + attempt_lines + integrity_lines:
        show(line)
    if not lines and not integrity_lines:
        show("Пока нет рекомендаций." if ru else "No current recommendations.")
        details = {
            "profile_required": ("Сначала настройте профиль кандидата.", "Set up your candidate profile first."),
            "paused": ("Подбор приостановлен. Его можно возобновить в настройках.",
                       "Matching is paused. Resume it in preferences."),
            "awaiting_refresh": ("Для текущих настроек ещё не подтверждён завершённый цикл подбора.",
                                 "No completed matching cycle is confirmed for the current preferences yet."),
            "no_current_matches": ("Цикл для текущих настроек завершён, но сейчас нет доступных рекомендаций. "
                                   "Попробуйте изменить настройки или проверить позже.",
                                   "A cycle completed for current preferences, but no recommendations are available now. "
                                   "Adjust preferences or check again later."),
        }
        if state in details:
            cycle = payload.get("matching_cycle")
            if state == "no_current_matches" and (
                    attempt_lines or (isinstance(cycle, dict) and
                    (cycle["freshness"] == "stale" or cycle["feed_status"] in ("all_failed", "partial_failure")))):
                show("Сейчас нет доступных рекомендаций. Проверьте позже: обновление могло быть неполным." if ru else
                     "No recommendations available now. Check again later: the update may be incomplete.")
            else:
                show(details[state][0 if ru else 1])
    for line in lines:
        show(line)
    if feedback and items:
        rate_one(api, items, lang, ask, show)


def undo_rating(api, lang="ru", ask=input, show=print):
    """Review saved negative ratings and explicitly retract one version."""
    ru = lang == "ru"
    result = api.request("GET", "/feedback/dismissed")
    items = result.get("dismissed")
    if (result.get("kind") != "negative_ratings_not_current_vacancies"
            or not isinstance(items, list) or len(items) > 30):
        raise ValueError("Invalid dismissed ratings")
    seen = set()
    for item in items:
        if (not isinstance(item, dict) or
                any(not isinstance(item.get(k), str) or not re.fullmatch(r"[0-9a-f]{64}", item[k])
                    for k in ("recommendation_id", "rating_version"))
                or item["recommendation_id"] in seen):
            raise ValueError("Invalid rating identity")
        seen.add(item["recommendation_id"])
    show("Последние отрицательные оценки, не список открытых вакансий." if ru else
         "Recent negative ratings, not a list of open vacancies.")
    if not items:
        show("Нет отрицательных оценок." if ru else "No negative ratings.")
        return
    for i, item in enumerate(items, 1):
        show(f"{i}. {safe_text(item.get('title'))} / {safe_text(item.get('company'))}")
    choice = ask("Номер для отмены, Enter — выход: " if ru else
                 "Rating number to retract, Enter to exit: ").strip()
    if choice not in {str(i) for i in range(1, len(items) + 1)}:
        return
    item = items[int(choice) - 1]
    show(f"{safe_text(item.get('title'))} / {safe_text(item.get('company'))}")
    if ask("Удалить отрицательную оценку? [y/N] " if ru else
           "Remove this negative rating? [y/N] ").strip().lower() != "y":
        return
    data = {k: item[k] for k in ("recommendation_id", "rating_version")}
    try:
        if api.request("POST", "/feedback/retract-rating", data).get("retracted") is not True:
            raise ValueError("Unconfirmed retraction")
    except (Exception, KeyboardInterrupt) as exc:
        if isinstance(exc, HTTPError) and exc.code == 409:
            show("Оценка изменилась. Откройте список заново." if ru else
                 "Rating changed. Reopen dismissed ratings.")
        else:
            show("Отмена не подтверждена. Повторной отправки не было." if ru else
                 "Retraction unconfirmed. No write was retried.")
        return
    show("Оценка удалена. Вакансия может вернуться после обновления, если подходит и актуальна." if ru else
         "Rating removed. The vacancy may return after refresh if eligible and fresh.")


def main():
    parser = argparse.ArgumentParser(description="Candidate shortlist (optional relevance feedback)")
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--feedback", action="store_true", help="Optionally rate one displayed recommendation")
    mode.add_argument("--undo", action="store_true", help="Review and retract one negative rating")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        api = CandidateAPI(args.origin, token)
        if args.undo:
            undo_rating(api, args.lang)
        else:
            run_shortlist(api, args.lang, feedback=args.feedback)
    except (Exception, KeyboardInterrupt) as exc:
        print("Shortlist interrupted:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
