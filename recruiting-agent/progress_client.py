"""Read-only candidate progress report; no inferred or verified outcomes."""
import argparse
import getpass
import os

from survey_client import CandidateAPI

STAGES = ("reply", "interview", "offer", "rejected", "withdrawn")
LABELS_RU = ("Ответы", "Интервью", "Офферы", "Отказы", "Отозванные отклики")
CATEGORIES = ("within_window", "after_window", "missing_event_time",
              "invalid_event_time", "not_reported")


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError("Invalid progress count")
    return value


def section(value, basis):
    if (not isinstance(value, dict) or value.get("basis") != basis
            or value.get("verified") is not False):
        raise ValueError("Unsupported progress evidence")
    return value


def progress_lines(status, lang="ru"):
    """Validate before displaying; no partial reports or invented dates."""
    ru = lang == "ru"
    labels = dict(zip(STAGES, LABELS_RU if ru else STAGES))

    def tr(russian, english):
        return russian if ru else english

    funnel = section(status["reported_application_funnel"],
                     "lifetime_candidate_reported_unique_jobs")
    applied = count(funnel["applications_reported"])
    no_followup = count(funnel["no_followup_reported"])
    if no_followup > applied:
        raise ValueError("Invalid follow-up count")
    lines = [tr("Мой прогресс — со слов кандидата, без независимой проверки.",
                "My progress — candidate-reported, not independently verified."),
             tr("Отклики (уникальные вакансии)", "Applications (unique jobs)") + f": {applied}",
             tr("Без отмеченного продолжения (не означает отказ)",
                "No follow-up reported (not a rejection)") + f": {no_followup}"]
    linked_counts = {}
    unlinked_counts = {}
    for stage in STAGES:
        row = funnel["among_reported_applications"][stage]
        n = count(row["reported_jobs"])
        missing = count(row["not_reported_jobs"])
        unlinked = count(funnel["stage_reports_without_application"][stage])
        if n + missing != applied or n > applied - no_followup:
            raise ValueError("Invalid funnel partition")
        linked_counts[stage] = n
        unlinked_counts[stage] = unlinked
        ratio = f"{n}/{applied}" if applied else tr("нет знаменателя", "no denominator")
        lines.append(f"{labels[stage]}: {ratio}; " +
                     tr("без отмеченного отклика", "without a reported application") +
                     f": {unlinked}")

    # Stages overlap, but every application with follow-up must appear in at least one.
    if sum(linked_counts.values()) < applied - no_followup:
        raise ValueError("Invalid follow-up coverage")

    cohort = section(status["reported_application_cohort"],
                     "candidate_reported_application_event_window")
    if cohort["window_seconds"] != 30 * 86400:
        raise ValueError("Unsupported observation window")
    mature = count(cohort["mature_applications"])
    recent = count(cohort["recent_applications"])
    undated = count(cohort["undated_applications"])
    invalid = count(cohort["invalid_application_times"])
    if mature + recent + undated + invalid != applied:
        raise ValueError("Invalid cohort denominator")
    lines.append(tr("Окно 30 дней от даты отклика", "30-day window from application date"))
    lines.append(tr("Зрелые / недавние / без даты / некорректная дата",
                    "Mature / recent / undated / invalid date") +
                 f": {mature} / {recent} / {undated} / {invalid}")
    mature_coverage = {}
    for stage in ("interview", "offer"):
        row = cohort["among_mature_applications"][stage]
        values = [count(row[k]) for k in CATEGORIES]
        if sum(values) != mature:
            raise ValueError("Invalid cohort partition")
        reported = mature - values[-1]
        linked = linked_counts[stage]
        if not reported <= linked <= reported + applied - mature:
            raise ValueError("Invalid cohort stage coverage")
        mature_coverage[stage] = (reported, values[0] + values[1])
        ratio = f"{values[0]}/{mature}" if mature else tr("нет знаменателя", "no denominator")
        lines.append(f"{labels[stage]}: " + tr("в окне", "within window") + f" {ratio}; " +
                     tr("позже / без даты / неверная дата / не отмечено",
                        "later / undated / invalid date / not reported") +
                     ": " + " / ".join(map(str, values[1:])))

    for stage in ("interview", "offer"):
        timing = section(status[stage + "_timing"], "candidate_reported_event_time")
        total = count(timing[stage + "s_reported"])
        pairs = count(timing["paired_" + stage + "s"])
        missing = count(timing["missing_event_times"])
        reversed_order = count(timing["out_of_order"])
        invalid = count(timing["invalid_event_times"]) if "invalid_event_times" in timing else None
        if invalid is not None and invalid > missing:
            raise ValueError("Invalid unusable timing count")
        duration = timing["median_applied_to_" + stage + "_seconds"]
        if pairs + missing + reversed_order != total:
            raise ValueError("Invalid timing partition")
        linked = linked_counts[stage]
        if total != linked + unlinked_counts[stage]:
            raise ValueError("Invalid timing stage total")
        reported, valid = mature_coverage[stage]
        if not valid <= pairs <= valid + linked - reported:
            raise ValueError("Invalid timing pair coverage")
        if pairs:
            if type(duration) not in (int, float) or not 0 <= duration <= 253402300799:
                raise ValueError("Invalid median")
            median = f"{duration / 3600:.2f} " + tr("ч", "h")
        else:
            if duration is not None:
                raise ValueError("Median without pairs")
            median = tr("нет данных", "unavailable")
        lines.append(f"{labels[stage]} — " +
                     tr("медиана от отклика (только известные пары)",
                        "median from application (known pairs only)") + f": {median}; " +
                     tr("пары / нет пригодной даты / обратный порядок",
                        "pairs / missing or unusable times / reversed order") +
                     f": {pairs} / {missing} / {reversed_order}" +
                     (tr("; из них с некорректной датой: ", "; of unusable, invalid dates: ") + str(invalid)
                      if invalid is not None else ""))
    lines.append(tr("Этапы могут пересекаться. Это не подтверждённая конверсия и не время от начала поиска.",
                    "Stages may overlap. Not verified conversion or time from search start."))
    return lines


def run_progress(api, lang="ru", show=print):
    for line in progress_lines(api.request("GET", "/status"), lang):
        show(line)


def main():
    parser = argparse.ArgumentParser(description="Candidate-reported hiring progress")
    parser.add_argument("--origin", default="http://127.0.0.1:8765")
    parser.add_argument("--lang", choices=("ru", "en"), default="ru")
    args = parser.parse_args()
    try:
        token = os.environ.get("RECRUITING_CANDIDATE_TOKEN") or getpass.getpass("Candidate token: ")
        run_progress(CandidateAPI(args.origin, token), args.lang)
    except (Exception, KeyboardInterrupt) as exc:
        print("Progress unavailable:", type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
