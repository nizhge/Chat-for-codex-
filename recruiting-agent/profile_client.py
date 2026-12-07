"""Candidate-controlled preference editing, no automatic or background writes."""
import argparse
import getpass
import os
import re
import unicodedata
from urllib.error import HTTPError

from history_client import safe_text
from survey_client import CandidateAPI

FIELDS = ("roles", "skills", "locations", "mode", "paused")
MODES = ("any", "remote", "hybrid", "onsite")


def snapshot(value):
    if not isinstance(value, dict) or set(value) != {"profile", "profile_version"}:
        raise ValueError("Invalid profile response")
    p, version = value["profile"], value["profile_version"]
    if (not isinstance(p, dict) or set(p) != set(FIELDS)
            or not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{64}", version)
            or p["mode"] not in MODES or type(p["paused"]) is not bool):
        raise ValueError("Invalid profile metadata")
    for field in FIELDS[:3]:
        values = p[field]
        if (not isinstance(values, list) or len(values) > 50
                or any(not isinstance(v, str) or not v.strip() or len(v) > 100
                       for v in values)):
            raise ValueError("Invalid profile terms")
    if not p["roles"]:
        raise ValueError("Missing desired roles")
    return {k: list(p[k]) if k in FIELDS[:3] else p[k] for k in FIELDS}, version


def read_terms(value, allow_empty):
    values = [" ".join(v.split()).casefold() for v in value.split(",") if v.strip()]
    if (len(values) > 50 or (not allow_empty and not values)
            or any(len(v) > 100 or any(unicodedata.category(c).startswith("C")
                                       for c in v) for v in values)):
        raise ValueError("Invalid terms")
    return sorted(set(values))


def describe(p, ru, show):
    names = ("Должности", "Навыки", "Локации") if ru else ("Roles", "Skills", "Locations")
    for field, name in zip(FIELDS[:3], names):
        show(name + ": " + (", ".join(safe_text(v) for v in p[field]) or "—"))
    mode_names = ({"any": "любой", "remote": "удалённый", "hybrid": "гибридный", "onsite": "офис"}
                  if ru else {x: x for x in MODES})
    show(("Формат: " if ru else "Mode: ") + mode_names[p["mode"]])
    show(("Подбор приостановлен: " + ("да" if p["paused"] else "нет")) if ru else
         "Matching paused: " + ("yes" if p["paused"] else "no"))


def run_status(api, lang="ru", show=print):
    """Inspect current preferences without offering or attempting a write."""
    ru = lang == "ru"
    unavailable = ("Не удалось прочитать настройки. Изменения не отправлялись." if ru else
                   "Could not read preferences. No changes sent.")
    try:
        current, _ = snapshot(api.request("GET", "/profile"))
    except HTTPError as exc:
        status = exc.code
        exc.close()
        if status == 409:
            show("Настройки недоступны. --recover проверит возможность восстановления." if ru else
                 "Preferences unavailable. --recover checks whether recovery is possible.")
        elif status == 404:
            show("Профиль не найден." if ru else "Profile not found.")
        else:
            show(unavailable)
        return 1
    except (Exception, KeyboardInterrupt):
        show(unavailable)
        return 1
    describe(current, ru, show)
    show("Это текущие настройки, а не подтверждение предыдущей записи. Изменения не отправлялись." if ru else
         "These are current preferences, not confirmation of an earlier write. No changes sent.")
    return 0


def run_profile(api, lang="ru", ask=input, show=print):
    ru = lang == "ru"
    current, version = snapshot(api.request("GET", "/profile"))
    describe(current, ru, show)
    if ask("Изменить предпочтения? [y/N] " if ru else
           "Edit preferences? [y/N] ").strip().lower() != "y":
        return
    proposed = dict(current)
    prompts = (("Должности", "Навыки", "Локации") if ru else
               ("Roles", "Skills", "Locations"))
    try:
        for field, label in zip(FIELDS[:3], prompts):
            hint = " (через запятую; Enter — оставить; - — очистить): " if ru else \
                   " (comma separated; Enter keeps; - clears): "
            answer = ask(label + hint).strip()
            if not answer:
                continue
            proposed[field] = read_terms("" if answer == "-" else answer, field != "roles")
        answer = ask("Формат any/remote/hybrid/onsite, Enter — оставить: " if ru else
                     "Mode any/remote/hybrid/onsite, Enter keeps: ").strip().lower()
        if answer:
            if answer not in MODES:
                raise ValueError("Invalid mode")
            proposed["mode"] = answer
        answer = ask("Приостановить подбор? y/n, Enter — оставить: " if ru else
                     "Pause matching? y/n, Enter keeps: ").strip().lower()
        if answer:
            if answer not in ("y", "n"):
                raise ValueError("Invalid pause choice")
            proposed["paused"] = answer == "y"
    except ValueError:
        show("Некорректные данные. Ничего не отправлено." if ru else
             "Invalid preferences. Nothing was sent.")
        return
    if proposed == current:
        show("Изменений нет." if ru else "No changes.")
        return
    describe(proposed, ru, show)
    if ask("Сохранить изменения? [y/N] " if ru else
           "Save changes? [y/N] ").strip().lower() != "y":
        return
    try:
        saved, saved_version = snapshot(api.request("PUT", "/profile/preferences",
                           {"profile": proposed, "expected_profile_version": version}))
        if saved != proposed or saved_version == version:
            raise ValueError("Unexpected saved profile")
    except HTTPError as exc:
        if exc.code == 409:
            show("Профиль изменился. Откройте настройки заново." if ru else
                 "Profile changed. Reopen preferences.")
        else:
            show("Сохранение не подтверждено. Проверьте настройки через --status." if ru else
                 "Save unconfirmed. Use --status to check current preferences.")
        exc.close()
        return
    except (Exception, KeyboardInterrupt):
        show("Сохранение не подтверждено. Проверьте настройки через --status." if ru else
             "Save unconfirmed. Use --status to check current preferences.")
        return
    show("Предпочтения сохранены. Подбор обновится в следующем цикле." if ru else
         "Preferences saved. Matching will update on the next cycle.")


def run_recovery(api, lang="ru", ask=input, show=print):
    """Explicit full replacement; never recover automatically after a failed edit."""
    ru = lang == "ru"
    unavailable = ("Восстановление недоступно. Откройте настройки заново." if ru else
                   "Recovery unavailable. Reopen preferences.")
    uncertain = ("Восстановление не подтверждено. Проверьте настройки через --status." if ru else
                 "Recovery unconfirmed. Use --status to check current preferences.")
    try:
        state = api.request("GET", "/profile/recovery")
        if (not isinstance(state, dict)
                or set(state) != {"profile_integrity_degraded", "profile_version"}
                or state["profile_integrity_degraded"] is not True
                or not isinstance(state["profile_version"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", state["profile_version"])):
            raise ValueError("Invalid recovery state")
        version = state["profile_version"]
    except HTTPError as exc:
        exc.close()
        show(unavailable)
        return
    except (Exception, KeyboardInterrupt):
        show(unavailable)
        return
    show("Настройки повреждены. Введите все предпочтения заново; история сохранится." if ru else
         "Preferences are damaged. Enter all preferences again; history is preserved.")
    proposed = {}
    labels = (("Должности", "Навыки", "Локации") if ru else
              ("Roles", "Skills", "Locations"))
    try:
        for field, label in zip(FIELDS[:3], labels):
            hint = (" (через запятую" if ru else " (comma separated")
            if field != "roles":
                hint += ("; - — явно очистить" if ru else "; - explicitly clears")
            raw = ask(label + hint + "): ")
            if any(not c.isprintable() or unicodedata.category(c).startswith("C") for c in raw):
                raise ValueError("Invisible input")
            raw = raw.strip()
            if raw == "-" and field != "roles":
                proposed[field] = []
            else:
                if not raw or raw == "-" or any(not x.strip() for x in raw.split(",")):
                    raise ValueError("Explicit terms required")
                values = read_terms(raw, False)
                if any(not v.isprintable() for v in values):
                    raise ValueError("Invisible normalized terms")
                proposed[field] = values
        mode = ask("Формат any/remote/hybrid/onsite: " if ru else
                   "Mode any/remote/hybrid/onsite: ").strip().lower()
        paused = ask("Приостановить подбор? y/n: " if ru else
                     "Pause matching? y/n: ").strip().lower()
        if mode not in MODES or paused not in ("y", "n"):
            raise ValueError("Explicit mode and pause required")
        proposed.update(mode=mode, paused=paused == "y")
        describe(proposed, ru, show)
        if ask("Заменить все предпочтения? [y/N] " if ru else
               "Replace all preferences? [y/N] ").strip().lower() != "y":
            return
    except (ValueError, EOFError, KeyboardInterrupt):
        show("Некорректные данные или отмена. Ничего не отправлено." if ru else
             "Invalid preferences or cancelled. Nothing was sent.")
        return
    try:
        saved, saved_version = snapshot(api.request("PUT", "/profile/recovery", {
            "profile": proposed, "expected_profile_version": version, "confirm_recovery": True}))
        if saved != proposed or saved_version == version:
            raise ValueError("Unexpected recovered profile")
    except HTTPError as exc:
        status = exc.code
        exc.close()
        show(unavailable if status in (404, 409) else uncertain)
        return
    except (Exception, KeyboardInterrupt):
        show(uncertain)
        return
    show("Предпочтения восстановлены. Подбор обновится в следующем цикле." if ru else
         "Preferences recovered. Matching will update on the next cycle.")


def main():
    parser = argparse.ArgumentParser(description="Read and edit existing candidate preferences")
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--recover", action="store_true", help="Explicitly replace damaged preferences")
    action.add_argument("--status", action="store_true", help="Read current preferences without edits")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        api = CandidateAPI(args.origin, token)
        if args.status:
            return run_status(api, args.lang)
        (run_recovery if args.recover else run_profile)(api, args.lang)
    except (Exception, KeyboardInterrupt) as exc:
        print("Profile interrupted:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
