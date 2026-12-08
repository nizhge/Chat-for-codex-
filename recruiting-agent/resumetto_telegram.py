"""Optional python-telegram-bot v22 host wiring for the candidate-only agent.

Install once before any handlers in the existing default handler group.
No token provisioning, unsolicited delivery, employer features or live bot startup.
The host supplies a trusted bridge and its authoritative consent-aware resolver.
"""
import re

from resumetto_feedback_adapter import ACTIONS, CALLBACK, DISMISSED_OPEN, HISTORY_ACTION, HISTORY_NEXT, RETRACT, STATES
from shortlist_client import attempt_labels, cycle_labels, display_url, integrity_labels
from history_client import safe_text
from resumetto_survey import OPEN as SURVEY_OPEN, render_survey
from profile_actions import CALLBACK as PROFILE_CALLBACK, TERM_FIELDS
from profile_client import snapshot

COMMAND = "agent_matches"
PREFIX = "raf:"
MAX_VISIBLE = 5
MAX_PAGES = 6  # Agent contract: at most 30 recommendations.
PAGE = re.compile(r"[1-6]")


class PageOutOfRange(ValueError):
    pass

STATUS = {
    "saved": ("Оценка сохранена.", "Rating saved."),
    "retracted": ("Оценка удалена. Вакансия может вернуться после обновления, если актуальна и подходит.",
                  "Rating removed. The vacancy may return after refresh if eligible and fresh."),
    "invalid_page": ("Используйте /agent_matches, /agent_matches 1–6, profile, settings, roles, skills, locations, progress, history, undo или survey.",
                     "Use /agent_matches, /agent_matches 1–6, profile, settings, roles, skills, locations, progress, history, undo or survey."),
    "invalid_profile_page": ("Используйте /agent_matches profile roles, skills или locations, затем номер страницы 1–5.",
                             "Use /agent_matches profile roles, skills or locations, then a page number 1–5."),
    "invalid_recovery": (
        "Восстановление: /agent_matches recover должности | навыки | локации | remote | n. "
        "Списки через запятую; - явно очищает навыки или локации. Формат any/remote/hybrid/onsite, пауза y/n. "
        "Все поля обязательны. Для длинных списков используйте терминал.",
        "Recovery: /agent_matches recover roles | skills | locations | remote | n. "
        "Comma-separated lists; - explicitly clears skills or locations. Mode any/remote/hybrid/onsite, pause y/n. "
        "All fields required. Use the terminal for long lists."),
    "recovery_unavailable": ("Восстановление недоступно или профиль изменился. Проверьте настройки и откройте восстановление заново.",
                             "Recovery unavailable or profile changed. Check settings and reopen recovery."),
    "recovery_saved": ("Предпочтения восстановлены. История сохранена; подбор обновится в следующем цикле.",
                       "Preferences recovered. History preserved; matching updates on the next cycle."),
    "recovery_unconfirmed": ("Восстановление не подтверждено. Проверьте /agent_matches profile (только просмотр); повторной отправки не было.",
                             "Recovery unconfirmed. Check /agent_matches profile (read-only); no write was retried."),
    "invalid_terms": ("Укажите список через запятую без пустых элементов; - очищает навыки или локации. Слишком длинный список измените в терминале.",
                      "Enter comma-separated terms without empty items; - clears skills or locations. Use the terminal for very long lists."),
    "settings_cancelled": ("Изменение отменено. Ничего не сохранено.",
                           "Change cancelled. Nothing was saved."),
    "terms_unchanged": ("Изменений нет. Ничего не сохранено.", "No changes. Nothing was saved."),
    "settings_saved": ("Настройки сохранены. Проверьте /agent_matches profile; подбор обновится в следующем цикле.",
                       "Settings saved. Check /agent_matches profile; matching will update on the next cycle."),
    "settings_unconfirmed": ("Сохранение не подтверждено. Проверьте /agent_matches profile (только просмотр); повторной отправки не было.",
                             "Save unconfirmed. Check /agent_matches profile (read-only); no write was retried."),
    "profile_read_conflict": ("Предпочтения недоступны. /agent_matches recover объяснит, как проверить возможность восстановления. Изменения не отправлялись.",
                              "Preferences unavailable. /agent_matches recover explains how to check whether recovery is possible. No changes sent."),
    "reopen_settings": ("Настройки изменились или кнопка устарела. Откройте /agent_matches settings.",
                        "Settings changed or the button expired. Reopen /agent_matches settings."),
    "profile_required": ("Профиль ещё не создан. Сначала настройте его.",
                         "No profile exists yet. Set up your profile first."),
    "page_missing": ("Список изменился. Показана первая страница.",
                     "The shortlist changed. Showing the first page."),
    "reopen": ("Кнопка устарела. Откройте /agent_matches заново.",
               "This button is stale. Reopen /agent_matches."),
    "reopen_history": ("История изменилась или кнопка устарела. Откройте /agent_matches history.",
                       "History changed or the button expired. Reopen /agent_matches history."),
    "history_saved": ("Этап сохранён со слов кандидата, дата неизвестна. Откройте /agent_matches history.",
                      "Candidate-reported stage saved, date unknown. Reopen /agent_matches history."),
    "history_dated_saved": ("Этап и дата сохранены со слов кандидата. Откройте /agent_matches history.",
                            "Candidate-reported stage and date saved. Reopen /agent_matches history."),
    "history_date_corrected": ("Дата исправлена со слов кандидата. Откройте /agent_matches history.",
                               "Candidate-reported date corrected. Reopen /agent_matches history."),
    "history_date_unchanged": ("Дата не изменилась. Ничего не сохранено.",
                               "Date unchanged. Nothing was saved."),
    "history_invalid_date": ("Некорректное время. Укажите прошедшее время с UTC-смещением. Ничего не сохранено.",
                             "Invalid event time. Specify a past time with UTC offset. Nothing was saved."),
    "history_cancelled": ("Отменено. Ничего не сохранено.", "Cancelled. Nothing was saved."),
    "history_unconfirmed": ("Сохранение не подтверждено. Проверьте /agent_matches history; повторной отправки не было.",
                            "Save unconfirmed. Check /agent_matches history; no write was retried."),
    "reopen_survey": ("Кнопка опроса устарела. Откройте /agent_matches survey заново.",
                      "This survey button is stale. Reopen /agent_matches survey."),
    "reopen_dismissed": ("Кнопка устарела. Откройте /agent_matches undo заново.",
                         "This button is stale. Reopen /agent_matches undo."),
    "unconfirmed": ("Сохранение не подтверждено. Не отправляйте оценку повторно автоматически.",
                    "Save unconfirmed. Do not automatically resubmit the rating."),
    "invalid": ("Кнопка недействительна.", "Invalid button."),
    "disabled": ("Подбор агента отключён.", "Agent matching is disabled."),
    "not_linked": ("Нет подтверждённой связи аккаунта с агентом.",
                   "No authorized link to the agent."),
    "busy": ("Предыдущее действие ещё выполняется. Проверьте позже.",
             "A previous action is still running. Check again later."),
    "unavailable": ("Подбор временно недоступен. Проверьте позже.",
                    "Matching is temporarily unavailable. Check again later."),
}
EMPTY = {
    "profile_required": ("Сначала настройте профиль кандидата.", "Set up your candidate profile first."),
    "paused": ("Подбор приостановлен.", "Matching is paused."),
    "awaiting_refresh": ("Обновление для текущих настроек ещё не подтверждено.",
                         "No completed update for current preferences is confirmed."),
    "no_current_matches": ("Сейчас нет доступных рекомендаций. Проверьте позже.",
                           "No current recommendations are available. Check again later."),
}
LABELS = {
    "good": ("Подходит", "Fits"),
    "not_fit": ("Не подходит", "Does not fit"),
    "wrong_role": ("Другая роль", "Wrong role"),
    "wrong_skills": ("Не те навыки", "Wrong skills"),
    "location": ("Локация", "Location"),
    "other": ("Другое", "Other"),
}


def private_identity(user, chat, message):
    """Only accept actual accessible private-chat messages from verified updates."""
    actor, chat_id = getattr(user, "id", None), getattr(chat, "id", None)
    message_chat = getattr(message, "chat", None)
    if (type(actor) is not int or actor <= 0 or getattr(user, "is_bot", True) is not False
            or type(chat_id) is not int or chat_id != actor
            or getattr(chat, "type", None) != "private"
            or message is None or getattr(message, "is_accessible", False) is not True
            or getattr(message_chat, "id", None) != chat_id
            or getattr(message_chat, "type", None) != "private"):
        return None
    return {"actor_id": actor, "chat_id": chat_id, "chat_type": "private"}


def bounded_text(value, units=65):
    """Bound plain text by UTF-16 units, including supplementary characters."""
    value = safe_text(value)
    data = value.encode("utf-16-le")
    if len(data) <= units * 2:
        return value
    return data[:(units - 1) * 2].decode("utf-16-le", errors="ignore") + "…"


def card_explanation(card, lang):
    evidence = card.get("explanation")
    labels = evidence.get(lang) if isinstance(evidence, dict) else None
    if (not isinstance(labels, list) or not 1 <= len(labels) <= 5
            or any(not isinstance(label, str) or not label.strip() for label in labels)):
        labels = ["Причина подбора недоступна." if lang == "ru"
                  else "Match explanation unavailable."]
    # Distinct-skill scoring adds a fifth valid label when both skill lists
    # are present. Share the existing per-card text budget instead of dropping
    # all evidence; keep the previous bound for ordinary explanations.
    units = min(65, (264 - len(labels)) // len(labels))
    return [bounded_text(label, units) for label in labels]


def card_source_context(card, lang, units=75):
    evidence = card.get("source_context")
    labels = evidence.get(lang) if isinstance(evidence, dict) else None
    if (not isinstance(labels, list) or not 2 <= len(labels) <= 4
            or any(not isinstance(label, str) or not label.strip() for label in labels)):
        labels = (["Условия работы по источнику недоступны.",
                   "Актуальность по источнику неизвестна."] if lang == "ru" else
                  ["Source work conditions unavailable.", "Source freshness unknown."])
    return [bounded_text(label, units) for label in labels]


def render_view(view, lang, button, markup, *, page=1):
    """Validate the view and render a bounded page from the current shortlist."""
    if type(page) is not int or not 1 <= page <= MAX_PAGES:
        raise ValueError("Invalid page")
    if not isinstance(view, dict):
        raise ValueError("Invalid shortlist view")
    state, cards = view.get("matching_state"), view.get("cards")
    if (state not in STATES or not isinstance(cards, list) or len(cards) > 30
            or (state == "ready") != bool(cards)):
        raise ValueError("Invalid shortlist view")
    idx = 0 if lang == "ru" else 1
    lines = [("Подбор агента. Открытость вакансий независимо не проверена.",
              "Agent shortlist. Vacancy availability is not independently verified.")[idx]]
    lines.append(("Отрицательная оценка может скрыть вакансию. /agent_matches undo.",
                  "Negative ratings may hide a vacancy. /agent_matches undo.")[idx])
    lines.append(("Текущие предпочтения: /agent_matches profile.",
                  "Current preferences: /agent_matches profile.")[idx])
    lines.extend(cycle_labels(view.get("matching_cycle"), state, lang))
    lines.extend(attempt_labels(view.get("automatic_matching_attempt"), state, lang))
    integrity = integrity_labels(view, state, lang)
    lines.extend(integrity)
    pages = max(1, (len(cards) + MAX_VISIBLE - 1) // MAX_VISIBLE)
    if page > pages:
        raise PageOutOfRange("Page no longer available")
    survey_row = [button(("Оценить сервис", "Rate the product")[idx], callback_data=SURVEY_OPEN)]
    progress_hint = ("Мой прогресс: /agent_matches progress.", "My progress: /agent_matches progress.")[idx]
    if not cards:
        if not integrity:
            lines.append(EMPTY[state][idx])
        if view.get("profile_integrity_degraded") is True:
            lines.append(("Восстановление: /agent_matches recover.",
                          "Recovery: /agent_matches recover.")[idx])
        lines.append(progress_hint)
        return "\n".join(lines), markup([survey_row])
    seen = set()
    rows = []
    start = (page - 1) * MAX_VISIBLE + 1
    end = min(len(cards), page * MAX_VISIBLE)
    lines.append((f"Страница {page}/{pages}. Показано {start}–{end} из {len(cards)} рекомендаций.",
                  f"Page {page}/{pages}. Showing {start}–{end} of {len(cards)} recommendations.")[idx])
    for i, card in enumerate(cards, 1):
        if not isinstance(card, dict):
            raise ValueError("Invalid shortlist card")
        callbacks = card.get("callbacks")
        if not isinstance(callbacks, dict) or set(callbacks) != set(ACTIONS):
            raise ValueError("Invalid shortlist actions")
        keys = set()
        for action, data in callbacks.items():
            match = CALLBACK.fullmatch(data) if isinstance(data, str) and len(data) <= 64 else None
            if not match or match[1] != action:
                raise ValueError("Invalid callback")
            keys.add(match[2])
        if len(keys) != 1 or seen.intersection(keys):
            raise ValueError("Duplicated or inconsistent card callbacks")
        seen.update(keys)
        if not start <= i <= end:
            continue
        url = display_url(card.get("source_url"))
        suffix = (" | Нет ссылки" if idx == 0 else " | No source link") if url is None else ""
        # Reserve space within the existing company budget for the status.
        company_units = 65 - len(suffix.encode("utf-16-le")) // 2
        lines.append(f"{i}. {bounded_text(card.get('title'))} / "
                     f"{bounded_text(card.get('company'), company_units)}{suffix}")
        # Reserve room for integrity warnings even on a full page of long labels.
        lines.extend(card_source_context(card, lang, units=67 if integrity else 75))
        lines.extend(card_explanation(card, lang))
        for actions in (("good", "not_fit"), ("wrong_role", "wrong_skills"),
                        ("location", "other")):
            rows.append([button(f"{i}. {LABELS[action][idx]}", callback_data=callbacks[action])
                         for action in actions])
        if url is not None:
            rows.append([button(f"{i}. " + ("Источник" if idx == 0 else "Source"), url=url)])
    rows.append(survey_row)
    if pages > 1:
        nav = []
        if page > 1:
            nav.append(button(("Назад", "Previous")[idx], callback_data=f"raf:page:{page - 1}"))
        if page < pages:
            nav.append(button(("Далее", "Next")[idx], callback_data=f"raf:page:{page + 1}"))
        rows.append(nav)
        lines.append(("Переход загружает актуальный список; прежние кнопки оценок устареют.",
                      "Navigation reloads the current list; previous rating buttons expire.")[idx])
    message = "\n".join(lines)
    if len(message.encode("utf-16-le")) // 2 > 4096:
        raise ValueError("Shortlist message exceeds Telegram limit")
    # Never crowd out recommendation evidence to advertise the progress view.
    with_hint = message + "\n" + progress_hint
    if len(with_hint.encode("utf-16-le")) // 2 <= 4096:
        message = with_hint
    return message, markup(rows)


def render_profile(profile, lang, *, editable=False):
    """Bound the preview; disclose omitted terms and never imply a full list."""
    ru = lang == "ru"
    if editable:
        lines = ["Текущие настройки подбора." if ru else "Current matching settings."]
    else:
        lines = ["Текущие предпочтения (только просмотр)." if ru else
                 "Current preferences (read-only)."]
    labels = ("Должности", "Навыки", "Локации") if ru else ("Roles", "Skills", "Locations")
    for key, label in zip(("roles", "skills", "locations"), labels):
        values = profile[key]
        preview = ", ".join(bounded_text(v, 100) for v in values[:5]) or "—"
        lines.append(f"{label} ({len(values)}): {preview}")
        if len(values) > 5:
            lines.append((f"Ещё {len(values) - 5} не показано." if ru else
                          f"{len(values) - 5} more not shown."))
    modes = {"any": "любой", "remote": "удалённый", "hybrid": "гибридный", "onsite": "офис"}
    lines.append(("Формат: " + modes[profile["mode"]]) if ru else "Mode: " + profile["mode"])
    lines.append(("Подбор приостановлен: " + ("да" if profile["paused"] else "нет")) if ru else
                 "Matching paused: " + ("yes" if profile["paused"] else "no"))
    lines.append("Длинные значения сокращены. Формат и пауза: /agent_matches settings. Замена списка: /agent_matches roles, skills или locations с новыми значениями через запятую." if ru else
                 "Long values are abbreviated. Mode and pause: /agent_matches settings. Replace a list: /agent_matches roles, skills or locations followed by comma-separated values.")
    if not editable:
        lines.append("Все значения: /agent_matches profile roles, skills или locations (по 10 на странице)." if ru else
                     "All terms: /agent_matches profile roles, skills or locations (10 per page).")
        lines.append("Это текущий снимок, а не подтверждение предыдущей записи. Изменения не отправлялись." if ru else
                     "This current snapshot is not confirmation of an earlier write. No changes sent.")
    return "\n".join(lines)


def render_profile_terms(profile, field, page, lang):
    """Bound each read-only page without truncating valid preference terms."""
    ru = lang == 'ru'
    values = profile[field]
    pages = max(1, (len(values) + 9) // 10)
    if not 1 <= page <= pages:
        return (f'Страница недоступна. Сейчас страниц: {pages}. Изменения не отправлялись.' if ru else
                f'Page unavailable. Current pages: {pages}. No changes sent.')
    label = dict(zip(TERM_FIELDS, ('Должности', 'Навыки', 'Локации') if ru else
                     ('Roles', 'Skills', 'Locations')))[field]
    lines = [f'{label} ({len(values)}): {page}/{pages}']
    offset = (page - 1) * 10
    lines.extend(f'{i}. {safe_text(v)}' for i, v in enumerate(values[offset:offset + 10], offset + 1))
    if not values:
        lines.append('Пустой список' if ru else 'Empty list')
    if page < pages:
        lines.append(f'/agent_matches profile {field} {page + 1}')
    lines.append('Каждая страница — новый снимок; список мог измениться. Изменения не отправлялись.' if ru else
                 'Each page is a new snapshot; the list may have changed. No changes sent.')
    return "\n".join(lines)


def render_settings(view, lang, button, markup):
    profile, buttons = view["profile"], view["buttons"]
    expected = {"resume" if profile["paused"] else "pause"}
    expected.update(mode for mode in ("any", "remote", "hybrid", "onsite") if mode != profile["mode"])
    if (not isinstance(buttons, dict) or set(buttons) != expected
            or any(not isinstance(v, str) or not PROFILE_CALLBACK.fullmatch(v)
                   for v in buttons.values())
            or len(set(buttons.values())) != len(buttons)):
        raise ValueError("Invalid settings buttons")
    labels = {
        "pause": ("Сохранить: пауза", "Save: pause matching"),
        "resume": ("Сохранить: возобновить", "Save: resume matching"),
        "any": ("Сохранить: любой формат", "Save: any mode"),
        "remote": ("Сохранить: удалённый", "Save: remote"),
        "hybrid": ("Сохранить: гибридный", "Save: hybrid"),
        "onsite": ("Сохранить: офис", "Save: onsite"),
    }
    idx = 0 if lang == "ru" else 1
    text = render_profile(profile, lang, editable=True) + "\n" + (
        "Выберите одно изменение. Нажатие сохранит его; остальные поля останутся прежними.",
        "Choose one change. Pressing a button saves it; other fields remain unchanged.")[idx]
    rows = [[button(labels[action][idx], callback_data=data)] for action, data in buttons.items()]
    return text, markup(rows)


def render_terms_preview(view, lang, button, markup):
    field, terms = view["field"], view["terms"]
    count, token = view["previous_count"], view["callback"]
    cancel = view["cancel_callback"]
    if (field not in TERM_FIELDS or not isinstance(terms, list) or len(terms) > 50
            or (field == "roles" and not terms)
            or any(not isinstance(v, str) or not v or len(v) > 100 or not v.isprintable()
                   for v in terms)
            or type(count) is not int or not 0 <= count <= 50
            or not isinstance(token, str) or not PROFILE_CALLBACK.fullmatch(token)
            or not isinstance(cancel, str) or not PROFILE_CALLBACK.fullmatch(cancel)
            or cancel == token):
        raise ValueError("Invalid terms preview")
    ru = lang == "ru"
    label = dict(zip(TERM_FIELDS, ("Должности", "Навыки", "Локации") if ru else
                     ("Roles", "Skills", "Locations")))[field]
    lines = [(f"{label}: полная замена ({count} → {len(terms)})." if ru else
              f"{label}: replace entire list ({count} → {len(terms)}).")]
    lines.extend([f"• {v}" for v in terms] or ["Пустой список" if ru else "Empty list"])
    lines.append("Остальные поля не меняются. Кнопки действуют 10 минут." if ru else
                 "Other fields stay unchanged. Buttons expire in 10 minutes.")
    text = "\n".join(lines)
    if len(text.encode("utf-16-le")) // 2 > 4096:
        raise ValueError("Terms preview exceeds Telegram limit")
    return text, markup([[button("Сохранить замену" if ru else "Save replacement", callback_data=token)],
                         [button("Отменить" if ru else "Cancel", callback_data=cancel)]])


def render_recovery_preview(view, lang, button, markup):
    # Validate shape again at the presentation boundary; no raw version displayed.
    profile, _ = snapshot({"profile": view["profile"], "profile_version": "0" * 64})
    token, cancel = view["callback"], view["cancel_callback"]
    if (not isinstance(token, str) or not PROFILE_CALLBACK.fullmatch(token)
            or not isinstance(cancel, str) or not PROFILE_CALLBACK.fullmatch(cancel)
            or token == cancel):
        raise ValueError("Invalid recovery callbacks")
    ru = lang == "ru"
    lines = ["Полная замена повреждённых предпочтений. История сохранится." if ru else
             "Replace all damaged preferences. History will be preserved."]
    labels = ("Должности", "Навыки", "Локации") if ru else ("Roles", "Skills", "Locations")
    for field, label in zip(TERM_FIELDS, labels):
        terms = profile[field]
        if any(not term.isprintable() for term in terms):
            raise ValueError("Invisible recovery term")
        lines.append(label + ": " + (", ".join(terms) or "—"))
    lines.append(("Формат: " if ru else "Mode: ") + profile["mode"])
    lines.append(("Пауза: " + ("да" if profile["paused"] else "нет")) if ru else
                 "Paused: " + ("yes" if profile["paused"] else "no"))
    lines.append("Кнопки действуют 10 минут." if ru else "Buttons expire in 10 minutes.")
    text = "\n".join(lines)
    if len(text.encode("utf-16-le")) // 2 > 4096:
        raise ValueError("Recovery preview exceeds Telegram limit")
    return text, markup([[button("Восстановить" if ru else "Recover preferences", callback_data=token)],
                         [button("Отменить" if ru else "Cancel", callback_data=cancel)]])


def render_dismissed(cards, lang, button, markup):
    if not isinstance(cards, list) or len(cards) > 30:
        raise ValueError("Invalid dismissed ratings")
    ru = lang == "ru"
    lines = ["Последние отрицательные оценки, не список открытых вакансий." if ru else
             "Recent negative ratings, not a list of open vacancies."]
    rows, seen = [], set()
    for i, card in enumerate(cards, 1):
        if not isinstance(card, dict):
            raise ValueError("Invalid rating card")
        data = card.get("callback")
        match = CALLBACK.fullmatch(data) if isinstance(data, str) and len(data) <= 64 else None
        if not match or match[1] != RETRACT or match[2] in seen:
            raise ValueError("Invalid retraction callback")
        seen.add(match[2])
        lines.append(f"{i}. {bounded_text(card.get('title'), 45)} / {bounded_text(card.get('company'), 45)}")
        rows.append([button(f"{i}. " + ("Удалить оценку" if ru else "Remove rating"),
                            callback_data=data)])
    if not cards:
        lines.append("Нет отрицательных оценок." if ru else "No negative ratings.")
    return "\n".join(lines), markup(rows) if rows else None


class TelegramFeedbackHandlers:
    """Explicit private-chat actions only; no delivery retries or parse mode."""
    def __init__(self, bridge, *, lang, button, markup):
        if lang not in ("ru", "en"):
            raise ValueError("Invalid language")
        self.bridge = bridge
        self.lang = lang
        self.button = button
        self.markup = markup

    async def _reply(self, message, text, keyboard=None):
        try:
            await message.reply_text(text, reply_markup=keyboard, parse_mode=None,
                                     disable_web_page_preview=True)
        except Exception:
            # A lost Telegram response is not a reason to replay an agent write.
            # Do not log the message, exception, callback or credential.
            return

    async def _status(self, message, result):
        state = result.get("status") if isinstance(result, dict) else None
        if state == "forbidden":
            return
        labels = STATUS.get(state, STATUS["unavailable"]) if isinstance(state, str) else STATUS["unavailable"]
        await self._reply(message, labels[0 if self.lang == "ru" else 1])

    async def open(self, update, context):
        # Only a new command message: never edited messages, callbacks or channels.
        message = getattr(update, "message", None)
        identity = private_identity(getattr(update, "effective_user", None),
                                    getattr(update, "effective_chat", None), message)
        if identity is None or getattr(update, "callback_query", None) is not None:
            return
        args = getattr(context, "args", None)
        if (isinstance(args, list) and len(args) == 3 and args[0] == "date"
                and all(isinstance(arg, str) for arg in args)):
            result = await self.bridge.preview_history_date(**identity, token=args[1], raw=args[2])
            await self._history_result(message, result)
            return
        if args == ["history"]:
            await self._history_result(message, await self.bridge.open_history(**identity))
            return
        if args == ["progress"]:
            result = await self.bridge.open_progress(**identity)
            if not isinstance(result, dict) or result.get("status") != args[0]:
                await self._status(message, result)
                return
            try:
                text = result["reports"][self.lang]
                if (not isinstance(text, str) or not text.strip()
                        or len(text.encode("utf-16-le")) // 2 > 4096):
                    raise ValueError("Invalid candidate report")
            except (ValueError, TypeError, KeyError):
                await self._status(message, {"status": "unavailable"})
                return
            await self._reply(message, text)
            return
        if isinstance(args, list) and args and args[0] == "profile":
            field, page = None, 1
            if len(args) != 1:
                if (len(args) not in (2, 3) or args[1] not in TERM_FIELDS
                        or (len(args) == 3 and (not isinstance(args[2], str)
                                              or not re.fullmatch(r"[1-5]", args[2])))):
                    await self._status(message, {"status": "invalid_profile_page"})
                    return
                field = args[1]
                if len(args) == 3:
                    page = int(args[2])
            result = await self.bridge.open_profile(**identity)
            if not isinstance(result, dict) or result.get("status") != "profile":
                await self._status(message, result)
                return
            try:
                text = (render_profile(result["profile"], self.lang) if field is None else
                        render_profile_terms(result["profile"], field, page, self.lang))
            except (ValueError, TypeError, KeyError):
                await self._status(message, {"status": "unavailable"})
                return
            await self._reply(message, text)
            return
        if args == ["settings"]:
            result = await self.bridge.open_settings(**identity)
            if not isinstance(result, dict) or result.get("status") != "settings":
                await self._status(message, result)
                return
            try:
                text, keyboard = render_settings(result, self.lang, self.button, self.markup)
            except (ValueError, TypeError, KeyError, AttributeError):
                await self._status(message, {"status": "unavailable"})
                return
            await self._reply(message, text, keyboard)
            return
        if (isinstance(args, list) and args and args[0] in TERM_FIELDS
                and all(isinstance(arg, str) for arg in args)):
            result = await self.bridge.preview_terms(**identity, field=args[0], raw=" ".join(args[1:]))
            if not isinstance(result, dict) or result.get("status") != "terms_preview":
                await self._status(message, result)
                return
            try:
                text, keyboard = render_terms_preview(result, self.lang, self.button, self.markup)
            except (ValueError, TypeError, KeyError):
                await self._status(message, {"status": "unavailable"})
                return
            await self._reply(message, text, keyboard)
            return
        if (isinstance(args, list) and args and args[0] == "recover"
                and all(isinstance(arg, str) for arg in args)):
            result = await self.bridge.preview_recovery(**identity, raw=" ".join(args[1:]))
            if not isinstance(result, dict) or result.get("status") != "recovery_preview":
                await self._status(message, result)
                return
            try:
                text, keyboard = render_recovery_preview(result, self.lang, self.button, self.markup)
            except (ValueError, TypeError, KeyError, AttributeError):
                await self._status(message, {"status": "unavailable"})
                return
            await self._reply(message, text, keyboard)
            return
        if args == ["undo"]:
            await self._open_dismissed(message, identity)
            return
        if args == ["survey"]:
            await self._survey_result(message, await self.bridge.open_survey(**identity))
            return
        if args is None or args == []:
            page = 1
        elif (isinstance(args, list) and len(args) == 1 and isinstance(args[0], str)
              and PAGE.fullmatch(args[0])):
            page = int(args[0])
        else:
            await self._status(message, {"status": "invalid_page"})
            return
        await self._open_page(message, identity, page)

    async def _history_result(self, message, result):
        if not isinstance(result, dict) or result.get("status") not in ("history", "history_choice", "history_confirm"):
            await self._status(message, result)
            return
        try:
            text, next_button = result["reports"][self.lang], result["next"]
            if (not isinstance(text, str) or not text.strip()
                    or len(text.encode("utf-16-le")) // 2 > 4096
                    or (next_button is not None and (not isinstance(next_button, str)
                        or not HISTORY_NEXT.fullmatch(next_button)))):
                raise ValueError("Invalid history view")
            rows = [] if next_button is None else [[self.button(
                "Более ранние записи" if self.lang == "ru" else "Earlier records",
                callback_data=next_button)]]
            actions = result["actions"]
            if not isinstance(actions, list) or len(actions) > 20:
                raise ValueError("Invalid history actions")
            for action in actions:
                data, label = action["data"], action[self.lang]
                if (not isinstance(data, str) or not HISTORY_ACTION.fullmatch(data)
                        or not isinstance(label, str) or not label.strip() or len(label) > 64):
                    raise ValueError("Invalid history action")
                rows.append([self.button(label, callback_data=data)])
            keyboard = self.markup(rows) if rows else None
        except (ValueError, TypeError, KeyError, AttributeError):
            await self._status(message, {"status": "unavailable"})
            return
        await self._reply(message, text, keyboard)

    async def _open_dismissed(self, message, identity):
        result = await self.bridge.open_dismissed(**identity)
        if not isinstance(result, dict) or result.get("status") != "dismissed":
            await self._status(message, result)
            return
        try:
            text, keyboard = render_dismissed(result.get("cards"), self.lang, self.button, self.markup)
        except (ValueError, TypeError, KeyError):
            await self._status(message, {"status": "unavailable"})
            return
        await self._reply(message, text, keyboard)

    async def _survey_result(self, message, result):
        if not isinstance(result, dict) or result.get("status") != "survey":
            if isinstance(result, dict) and result.get("status") == "reopen":
                result = {"status": "reopen_survey"}
            await self._status(message, result)
            return
        try:
            text, keyboard = render_survey(result, self.lang, self.button, self.markup)
        except (ValueError, KeyError, TypeError, AttributeError):
            await self._status(message, {"status": "unavailable"})
            return
        await self._reply(message, text, keyboard)

    async def _open_page(self, message, identity, page):
        result = await self.bridge.open_private(**identity)
        if not isinstance(result, dict) or result.get("status") != "opened":
            await self._status(message, result)
            return
        try:
            text, keyboard = render_view(result.get("view"), self.lang, self.button, self.markup, page=page)
        except PageOutOfRange:
            # The fresh read already superseded the old rating buttons. Render
            # its first page instead of forcing another read or leaving no cards.
            try:
                text, keyboard = render_view(result.get("view"), self.lang, self.button,
                                             self.markup, page=1)
                text = STATUS["page_missing"][0 if self.lang == "ru" else 1] + "\n" + text
            except (ValueError, TypeError, KeyError, OverflowError):
                await self._status(message, {"status": "unavailable"})
                return
        except (ValueError, TypeError, KeyError, OverflowError):
            await self._status(message, {"status": "unavailable"})
            return
        await self._reply(message, text, keyboard)

    async def callback(self, update, context):
        query = getattr(update, "callback_query", None)
        data = getattr(query, "data", None)
        if not isinstance(data, str) or not data.startswith(PREFIX):
            return
        # Acknowledge owned callbacks before potentially slow authorization or I/O.
        # On failed acknowledgement do not perform a new write.
        try:
            await query.answer()
        except Exception:
            return
        message = getattr(query, "message", None)
        user = getattr(query, "from_user", None)
        identity = private_identity(user, getattr(update, "effective_chat", None), message)
        if (identity is None or getattr(getattr(update, "effective_user", None), "id", None)
                != identity["actor_id"]):
            return
        if data == SURVEY_OPEN:
            # Explicit navigation only: reauthorize, no implicit consent or rating.
            await self._survey_result(message, await self.bridge.open_survey(**identity))
            return
        if data == DISMISSED_OPEN:
            # Navigation only: reauthorize the candidate and issue fresh,
            # version-bound retraction buttons. Never retract on this click.
            await self._open_dismissed(message, identity)
            return
        if data.startswith("raf:page:"):
            page = data[len("raf:page:"):]
            if not PAGE.fullmatch(page):
                await self._status(message, {"status": "invalid_page"})
                return
            # Navigation is a fresh authorized read, never a feedback write.
            await self._open_page(message, identity, int(page))
            return
        result = await self.bridge.dispatch_callback(**identity, data=data)
        match = CALLBACK.fullmatch(data)
        if (match and match[1] in ACTIONS and ACTIONS[match[1]][0] == 0
                and isinstance(result, dict) and result.get("status") == "saved"):
            ru = self.lang == "ru"
            text = ("Оценка сохранена. Эта версия вакансии может быть скрыта." if ru else
                    "Rating saved. This vacancy version may be hidden.")
            keyboard = self.markup([[self.button(
                "Просмотреть или отменить оценки" if ru else "Review or undo ratings",
                callback_data=DISMISSED_OPEN)]])
            await self._reply(message, text, keyboard)
            return
        if data.startswith("raf:survey:"):
            await self._survey_result(message, result)
        elif data.startswith("raf:history:"):
            await self._history_result(message, result)
        else:
            if (data.startswith("raf:retract:") and isinstance(result, dict)
                    and result.get("status") == "reopen"):
                result = {"status": "reopen_dismissed"}
            await self._status(message, result)


def install(application, bridge, *, enabled=False, lang="ru"):
    """Optional PTB adapter; disabled does not import Telegram or register routes.

    Host must explicitly opt in here AND enable the bridge. Install at startup
    before any group 0 handlers, not in a separate group. Reject a late or
    duplicate installation without modifying the host's existing routes.
    Other groups remain the host's responsibility (e.g. activity observers).
    """
    if type(enabled) is not bool:
        raise ValueError("Invalid enable flag")
    if not enabled:
        return None
    # PTB dispatches the first matching handler per group. Appending after
    # existing routes could silently shadow agent commands or callbacks.
    if application.handlers.get(0):
        raise ValueError("Install agent routes before any group 0 handlers")
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import CallbackQueryHandler, CommandHandler
    handlers = TelegramFeedbackHandlers(bridge, lang=lang, button=InlineKeyboardButton,
                                        markup=InlineKeyboardMarkup)
    application.add_handler(CommandHandler(COMMAND, handlers.open), group=0)
    application.add_handler(CallbackQueryHandler(handlers.callback, pattern=r"^raf:"), group=0)
    return handlers
