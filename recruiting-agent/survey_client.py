"""Optional synchronous candidate survey reference client; no Telegram dependency."""
import argparse
import getpass
import json
import os
import re
import secrets
from http.client import HTTPException
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

CONTEXTS = ("recommendations_viewed", "product_used", "draft_reviewed")
QUESTIONS_RU = {
    "satisfaction.matching": "Насколько тебе подходят эти вакансии?",
    "satisfaction.overall": "Насколько ты доволен сервисом?",
    "satisfaction.application_drafts": "Насколько полезен текст отклика?",
}
REASONS_RU = {
    "not_enough_value": "Мало пользы", "missing_feature": "Не хватает функции",
    "difficult_to_use": "Неудобно пользоваться", "wrong_role": "Не та должность",
    "wrong_location": "Не та локация", "wrong_skills": "Не те навыки",
    "outdated_vacancies": "Устаревшие вакансии", "confusing_navigation": "Непонятная навигация",
    "too_many_steps": "Слишком много действий", "unclear_next_step": "Непонятно, что делать дальше",
    "generic_text": "Шаблонный текст", "inaccurate_content": "Неточности",
    "difficult_to_edit": "Сложно редактировать", "slow_response": "Медленная работа",
    "error": "Ошибка", "lost_progress": "Потерян прогресс", "other": "Другое",
}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise ValueError("Redirects are disabled")


class CandidateAPI:
    """Use a candidate token only, over HTTPS or an explicit loopback connection."""
    def __init__(self, origin, token):
        p = urlsplit(origin)
        if (not p.hostname or p.username or p.password or p.query or p.fragment
                or p.path not in ("", "/") or
                (p.scheme != "https" and not (p.scheme == "http" and p.hostname in
                                               ("127.0.0.1", "::1", "localhost")))):
            raise ValueError("Expected HTTPS or loopback HTTP origin")
        if not isinstance(token, str) or not token.isascii() or not token or any(
                ord(c) <= 32 or ord(c) == 127 for c in token):
            raise ValueError("Invalid candidate token")
        self.origin = origin.rstrip("/")
        self.token = token

    def request(self, method, path, data=None):
        history_route = method == "GET" and re.fullmatch(
            r"/recommendations/history\?limit=(?:[1-9]|[1-9][0-9]|100)(?:&after=[0-9a-f]{64})?", path)
        if not history_route and (method, path) not in {
            ("GET", "/profile"), ("PUT", "/profile/preferences"),
            ("GET", "/profile/recovery"), ("PUT", "/profile/recovery"),
            ("GET", "/status"), ("GET", "/recommendations"), ("GET", "/satisfaction/preferences"),
            ("PUT", "/satisfaction/preferences"), ("POST", "/satisfaction/prompt"),
            ("POST", "/satisfaction"), ("POST", "/satisfaction/skip"),
            ("POST", "/satisfaction/receipt"), ("POST", "/feedback"),
            ("POST", "/feedback/outcome-date"), ("POST", "/feedback/current-rating"),
            ("POST", "/feedback/new-outcome"),
            ("GET", "/feedback/dismissed"), ("POST", "/feedback/retract-rating"),
        }:
            raise ValueError("Unsupported client route")
        request = Request(self.origin + path, method=method,
                          data=None if data is None else json.dumps(data).encode(),
                          headers={"Authorization": "Bearer " + self.token,
                                   "Content-Type": "application/json", "Accept": "application/json"})
        with build_opener(NoRedirect()).open(request, timeout=10) as response:
            # Bounded HTTPResponse.read(n) can return a valid JSON prefix at EOF
            # without raising IncompleteRead, even with a larger Content-Length.
            expected = response.length
            raw = response.read(1_048_577)
            if expected is not None and len(raw) != expected:
                raise ValueError("Incomplete API response")
        if len(raw) > 1_048_576:
            raise ValueError("Response too large")
        result = json.loads(raw)
        if not isinstance(result, dict):
            raise ValueError("Invalid API response")
        return result


class SurveySession:
    """One short-lived interaction per authenticated candidate, not a background poller.

    The caller owns session identity and serializes callbacks. Do not share an instance
    between candidates or persist callbacks across a user/session switch.
    """
    def __init__(self, api):
        self.api = api
        self.pending = None
        self.retry = None
        self.generation = 0
        self.uncertain = None
        self.follow_up_unavailable = False

    def clear(self):
        self.pending = None
        self.retry = None
        self.uncertain = None
        self.follow_up_unavailable = False
        self.generation += 1

    def skip(self):
        pending = self.pending
        self.clear()
        if pending:
            payload = pending[2]
            self.api.request("POST", "/satisfaction/skip", {
                key: payload[key] for key in ("release", "area", "interaction_token")})

    def preferences(self):
        return self.api.request("GET", "/satisfaction/preferences")["enabled"] is True

    def consent(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Expected boolean")
        self.clear()
        return self.api.request("PUT", "/satisfaction/preferences", {"enabled": enabled})

    def current(self, release):
        return (self.preferences() and
                self.api.request("GET", "/status")["release"] == release)

    def begin(self, context):
        if context not in CONTEXTS:
            raise ValueError("Unknown context")
        if self.pending:
            self.skip()
        self.uncertain = None
        self.follow_up_unavailable = False
        self.generation += 1
        if not self.preferences():
            self.retry = None
            return None
        if not self.retry or self.retry[0] != context:
            self.retry = (context, secrets.token_hex(24))
        # Keep the same key only if the caller explicitly retries an uncertain begin.
        prompt = self.api.request("POST", "/satisfaction/prompt", {
            "context": context, "request_id": self.retry[1]})["prompt"]
        if not prompt or not self.current(prompt["release"]):
            self.retry = None
            return None
        self.retry = None
        self.pending = ("rating", self.generation, prompt)
        return self.generation, prompt

    def take(self, phase, generation):
        if not self.pending or self.pending[:2] != (phase, generation):
            raise ValueError("Inactive survey interaction")
        payload = self.pending[2]
        self.clear()  # Consume locally before I/O; never replay an uncertain answer.
        if not self.current(payload["release"]):
            raise ValueError("Survey no longer current or enabled")
        return payload

    def rate(self, generation, rating):
        if type(rating) is not int or not 1 <= rating <= 5:
            raise ValueError("Expected rating 1–5")
        prompt = self.take("rating", generation)
        result = self.submit_answer({
            "release": prompt["release"], "area": prompt["area"], "rating": rating,
            "interaction_token": prompt["interaction_token"]})
        return self.restore_follow_up(prompt, rating, result)

    def submit_answer(self, data):
        self.uncertain = data
        result = self.api.request("POST", "/satisfaction", data)
        if result.get("accepted") is not True or result.get("release") != data["release"]:
            raise ValueError("Answer receipt not confirmed")
        self.uncertain = None
        return result

    def restore_follow_up(self, prompt, rating, result):
        follow = result.get("follow_up")
        if not follow:
            return None
        # The answer is already confirmed. A failed optional-question read must
        # neither downgrade that confirmation nor expose an unchecked callback.
        try:
            if not self.current(prompt["release"]):
                return None
            if (follow["release"], follow["area"], follow["rating"]) != (
                    prompt["release"], prompt["area"], rating):
                raise ValueError("Unexpected follow-up identity")
            codes = follow["reason_codes"]
            token = follow["interaction_token"]
            if (type(follow["rating"]) is not int
                    or not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{48}", token)
                    or not isinstance(codes, list) or not codes
                    or not all(isinstance(code, str) and code in REASONS_RU for code in codes)
                    or len(set(codes)) != len(codes)
                    or follow["question_key"] != "satisfaction.reason." + prompt["area"]
                    or not isinstance(follow["question"], str) or not follow["question"].strip()):
                raise ValueError("Invalid follow-up contract")
        except (OSError, HTTPException, ValueError, KeyError, TypeError):
            self.follow_up_unavailable = True
            return None
        self.pending = ("reason", self.generation, follow)
        return self.generation, follow

    def recover_answer(self):
        """Return (confirmed, optional follow-up); never replay an answer."""
        if self.uncertain is None:
            raise ValueError("No uncertain answer")
        data = self.uncertain
        result = self.api.request("POST", "/satisfaction/receipt", {
            key: data[key] for key in ("release", "area", "interaction_token")})
        if result.get("accepted") is not True:
            return False, None
        if result.get("release") != data["release"]:
            raise ValueError("Unexpected receipt identity")
        self.uncertain = None
        follow = self.restore_follow_up(data, data["rating"], result) if "reason" not in data else None
        return True, follow

    def reason(self, generation, code):
        if (not self.pending or self.pending[:2] != ("reason", generation)
                or code not in self.pending[2]["reason_codes"]):
            raise ValueError("Invalid or stale reason")
        follow = self.take("reason", generation)
        return self.submit_answer({
            "release": follow["release"], "area": follow["area"],
            "rating": follow["rating"], "reason": code,
            "interaction_token": follow["interaction_token"]})


def confirm_answer(session, submit, ru, ask, show):
    """Offer one explicit read-only receipt check; never replay the answer."""
    try:
        return True, submit()
    except Exception:
        if session.uncertain is None:
            raise
    choice = ask("Ответ не подтверждён. Проверить сохранение? [y/N] " if ru else
                 "Answer unconfirmed. Check whether it was saved? [y/N] ").strip().lower()
    if choice == "y":
        try:
            confirmed, follow = session.recover_answer()
            if confirmed:
                return True, follow
        except Exception:
            # A lookup failure is not proof that an answer was unsaved.
            pass
    show("Сохранение не подтверждено. Повторной отправки не было." if ru else
         "Save unconfirmed. No answer was resent.")
    return False, None


def run_interaction(session, context, lang="ru", ask=input, show=print):
    """Render a single in-context question, with explicit consent, skip and opt-out."""
    ru = lang == "ru"
    if not session.preferences():
        choice = ask("Разрешить редкие вопросы о сервисе? [y/N] " if ru else
                     "Allow occasional product questions? [y/N] ").strip().lower()
        if choice != "y":
            return
        session.consent(True)
    item = session.begin(context)
    if not item:
        return
    generation, prompt = item
    show(QUESTIONS_RU.get(prompt["question_key"], prompt["question"]) if ru else prompt["question"])
    choice = ask("1–5 (1 плохо, 5 отлично), s — пропустить, x — отключить: " if ru else
                 "1–5 (1 poor, 5 excellent), s skip, x opt out: ").strip().lower()
    if choice == "x":
        session.consent(False)
        return
    if choice not in ("1", "2", "3", "4", "5"):
        session.skip()
        return
    confirmed, item = confirm_answer(
        session, lambda: session.rate(generation, int(choice)), ru, ask, show)
    if not confirmed:
        return
    show("Спасибо, оценка сохранена." if ru else "Thanks, rating saved.")
    if session.follow_up_unavailable:
        show("Дополнительный вопрос недоступен. Оценка сохранена." if ru else
             "Optional question unavailable. Your rating is saved.")
    if not item:
        return
    generation, follow = item
    show("Что можно улучшить?" if ru else follow["question"])
    codes = follow["reason_codes"]
    for index, code in enumerate(codes, 1):
        show(f"{index}. " + (REASONS_RU.get(code, code) if ru else code.replace("_", " ")))
    choice = ask("Номер причины, s — пропустить, x — отключить: " if ru else
                 "Reason number, s skip, x opt out: ").strip().lower()
    if choice == "x":
        session.consent(False)
    elif choice in tuple(str(i) for i in range(1, len(codes) + 1)):
        confirmed, _ = confirm_answer(
            session, lambda: session.reason(generation, codes[int(choice) - 1]), ru, ask, show)
        if not confirmed:
            return
        show("Спасибо, причина сохранена." if ru else "Thanks, reason saved.")
    else:
        session.skip()


def main():
    parser = argparse.ArgumentParser(description="Optional candidate survey reference")
    parser.add_argument("context", choices=CONTEXTS + ("opt-out",))
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        session = SurveySession(CandidateAPI(args.origin, token))
        if args.context == "opt-out":
            session.consent(False)
            print("Optional surveys disabled.")
        else:
            run_interaction(session, args.context, args.lang)
    except (Exception, KeyboardInterrupt) as exc:
        # Never print tokens, response bodies, URLs or candidate payloads.
        print("Survey interrupted:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
