"""Explicit, ephemeral satisfaction UI using the existing guarded survey API.

The shared async bridge serializes per-actor calls and reauthorizes each one.
No prompts are sent unsolicited. No server interaction token leaves this module.
"""
import re
import secrets
import time

from survey_client import REASONS_RU, SurveySession

OPEN = "raf:survey:open"
CALLBACK = re.compile(r"raf:survey:([0-9a-f]{24}):([a-z0-9_]{1,24})")
REASONS = ("not_enough_value", "missing_feature", "difficult_to_use", "other")
TEXT = {
    "consent": ("Разрешить редкие вопросы об удобстве и полезности сервиса? Это добровольно.",
                "Allow occasional questions about the usefulness of the product? This is optional."),
    "rating": ("Насколько вы довольны сервисом? 1 — плохо, 5 — отлично.",
               "How satisfied are you with the product? 1 — poor, 5 — excellent."),
    "reason": ("Спасибо, оценка сохранена. Что можно улучшить?",
               "Thanks, rating saved. What could we improve?"),
    "none": ("Сейчас нет нового вопроса. Можно отключить опросы.",
             "No new question is available now. You can disable surveys."),
    "declined": ("Согласие не предоставлено.", "Consent not given."),
    "skipped": ("Вопрос закрыт.", "Question dismissed."),
    "off": ("Опросы отключены.", "Optional surveys disabled."),
    "saved": ("Спасибо, оценка сохранена.", "Thanks, rating saved."),
    "reason_saved": ("Спасибо, причина сохранена.", "Thanks, reason saved."),
    "uncertain": ("Сохранение не подтверждено. Можно проверить его без повторной отправки.",
                  "Save unconfirmed. You can check it without resending the answer."),
    "closed_unknown": ("Проверка закрыта. Сохранение не подтверждено.",
                       "Check closed. Save remains unconfirmed."),
}
LABELS = {
    "enable": ("Разрешить", "Allow"),
    "decline": ("Не сейчас", "Not now"),
    "skip": ("Пропустить", "Skip"),
    "off": ("Отключить опросы", "Disable surveys"),
    "check": ("Проверить сохранение", "Check save"),
    "close": ("Закрыть проверку", "Close check"),
}
for code in REASONS:
    LABELS[code] = (REASONS_RU[code], code.replace("_", " ").capitalize())
for n in range(1, 6):
    LABELS[str(n)] = (str(n), str(n))


class SurveyButtons:
    """One bounded screen per authorized binding; restart/relink expires buttons."""
    def __init__(self, api, *, clock=time.monotonic):
        self.session = SurveySession(api)
        self.clock = clock
        self.screen = None

    def _view(self, phase, actions=(), generation=None):
        token = secrets.token_hex(12)
        self.screen = (phase, token, tuple(actions), generation, self.clock() + 600) if actions else None
        return {"status": "survey", "phase": phase,
                "buttons": {a: "raf:survey:" + token + ":" + a for a in actions}}

    def open(self):
        # Reopening an unexpired current question is a read-only refresh.
        previous = self.screen
        self.screen = None
        if not self.session.preferences():
            self.session.clear()
            return self._view("consent", ("enable", "decline"))
        if self.session.uncertain is not None:
            return self._uncertain()
        pending = self.session.pending
        if (previous and self.clock() < previous[4] and pending
                and pending[:2] == (previous[0], previous[3])
                and self.session.current(pending[2]["release"])):
            return self._view(previous[0], previous[2], previous[3])
        item = self.session.begin("product_used")
        if not item:
            return self._view("none", ("off",))
        generation, prompt = item
        if prompt.get("area") != "overall" or prompt.get("question_key") != "satisfaction.overall":
            raise ValueError("Unexpected question")
        return self._view("rating", ("1", "2", "3", "4", "5", "skip", "off"), generation)

    def _uncertain(self):
        return self._view("uncertain", ("check", "close", "off"))

    def _rating_saved(self, item):
        if item:
            generation, follow = item
            codes = follow.get("reason_codes")
            if (isinstance(codes, list) and codes
                    and all(isinstance(code, str) and code in REASONS for code in codes)
                    and len(codes) == len(set(codes))):
                return self._view("reason", tuple(codes) + ("skip", "off"), generation)
        return self._view("saved", ("off",))

    def _recover(self):
        data = self.session.uncertain
        if data is None:
            return {"status": "reopen"}
        is_reason = "reason" in data
        try:
            # POST receipt is a lookup, never a replay of the answer.
            confirmed, follow = self.session.recover_answer()
        except Exception:
            return self._uncertain()
        if not confirmed:
            return self._uncertain()
        if is_reason:
            return self._view("reason_saved", ("off",))
        return self._rating_saved(follow)

    def submit(self, data):
        match = CALLBACK.fullmatch(data) if isinstance(data, str) and len(data) <= 64 else None
        if not match:
            return {"status": "invalid"}
        screen = self.screen
        if (not screen or match[1] != screen[1] or match[2] not in screen[2]
                or self.clock() >= screen[4]):
            return {"status": "reopen"}
        phase, _, _, generation, _ = screen
        action = match[2]
        self.screen = None  # Consume all alternatives before I/O.
        if action == "decline":
            self.session.clear()
            return self._view("declined")
        if action == "enable":
            if self.session.consent(True).get("enabled") is not True:
                return {"status": "unconfirmed"}
            return self.open()
        if action == "off":
            if self.session.consent(False).get("enabled") is not False:
                return {"status": "unconfirmed"}
            return self._view("off")
        if phase == "uncertain":
            if action == "check":
                return self._recover()
            if action == "close":
                self.session.clear()
                return self._view("closed_unknown")
        if action == "skip":
            self.session.skip()
            return self._view("skipped")
        if phase == "rating":
            try:
                item = self.session.rate(generation, int(action))
            except Exception:
                if self.session.uncertain is not None:
                    return self._uncertain()
                raise
            return self._rating_saved(item)
        if phase == "reason":
            try:
                self.session.reason(generation, action)
            except Exception:
                if self.session.uncertain is not None:
                    return self._uncertain()
                raise
            return self._view("reason_saved", ("off",))
        return {"status": "invalid"}


def render_survey(result, lang, button, markup):
    phase, actions = result["phase"], result["buttons"]
    idx = 0 if lang == "ru" else 1
    text = TEXT[phase][idx]
    rows = []
    for action, data in actions.items():
        match = CALLBACK.fullmatch(data)
        if not match or match[2] != action or len(data.encode()) > 64:
            raise ValueError("Invalid survey callback")
        item = button(LABELS[action][idx], callback_data=data)
        if action in ("2", "3", "4", "5") and rows:
            rows[-1].append(item)
        else:
            rows.append([item])
    return text, markup(rows) if rows else None
