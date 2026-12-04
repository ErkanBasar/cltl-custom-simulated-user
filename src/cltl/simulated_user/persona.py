"""A persona for the simulated user: who they are (profile and background) and what happened
to them (events, a list of daily entries), read from a JSON file (data/personas.json),
and turned into the system prompt of SimulatedUserImpl(), with the events of the days
since the last conversation.

TODO: Generalize Persona() and make space to create any type of personality, not just diabetes patient.
"""
import dataclasses
import json
import logging
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# How each event category is introduced in the prompt.
EVENT_PROMPTS = {
    "exercise": "Exercise you did",
    "measurement": "Measurements you took",
    "sleep": "How you slept",
    "take_food": "What you ate",
    "take_drink": "What you drank",
    "take_medicine": "Medication you took",
    "advise": "Advice you got from health professionals",
    "social": "Social activities you took part in",
    "diet": "How well you stuck to your diet",
    "treatment": "Treatments and check-ups you had",
    "physical_condition": "How you felt physically",
    "social_condition": "How things were socially",
    "mental_condition": "How you felt mentally",
    "symptom": "Symptoms you experienced",
    "other": "Other things you did (not about your health)"
}

def load_persona(path: str, name: str) -> dict:
    """Loads a single persona from a JSON file of personas, matched by name.

    Parameters
    ----------
    path : str
        Path to the JSON file holding a list of persona objects.
    name : str
        Name of the persona to load.

    Returns
    -------
    dict
        The JSON object of the matching persona.
    """
    if not name:
        raise ValueError("Name is required for loading a persona")
    with open(Path(path), encoding="utf-8") as f:
        personas = json.load(f)
    names = [(persona.get("profile") or {}).get("name") or "" for persona in personas]
    for persona, persona_name in zip(personas, names):
        if persona_name.strip().lower() == name.strip().lower():
            return persona
    raise ValueError(f"No persona {name!r} in {path}, only {names}")

@dataclasses.dataclass
class Persona:
    """A persona the simulated user role-plays.

    Attributes
    ----------
    name : str
        Name of the persona, taken from ``profile.name``.
    profile : dict of {str : object}
        Facts about the persona, such as name, age and condition.
    events : list of dict
        Daily entries, each with an ISO ``date`` (YYYY-MM-DD; parsed to `datetime.date`) and
        the events of that day keyed by event category (see `EVENT_PROMPTS`).
    background : str
        Free-text background story of the persona.
    """
    name: str
    profile: Dict[str, object]
    events: List[Dict[str, object]]
    background: str

    @classmethod
    def from_dict(cls, data: dict) -> "Persona":
        """Creates a Persona from its JSON object, as returned by `load_persona`.

        Parameters
        ----------
        data : dict
            The persona's JSON object, with a ``profile`` dict (which must contain at least
            ``name``), an ``events`` list of daily entries and a ``content`` string with the
            background.

        Returns
        -------
        Persona
            The persona object built from `data`.
        """
        profile = data.get("profile") or {}
        if not profile.get("name"):
            raise ValueError("A persona needs profile.name")
        return cls(name=str(profile["name"]).strip(),
                   profile=profile,
                   events=data.get("events") or [],
                   background=(data.get("content") or "").strip())

    def __post_init__(self):
        # Parse the dates once (into a new list to avoid changing the original JSON)
        self.events = [{**day, "date": date.fromisoformat(day["date"])}
                       for day in self.events if day.get("date")]

    def get_days_between(self, since: Optional[date], until: date) -> List[Dict[str, object]]:
        """Selects the daily entries of the persona's events within a date range.

        Entries without a ``date`` key are skipped.

        Parameters
        ----------
        since : date or None
            Start of the range (exclusive). When None, only the most recent entry up to
            `until` is selected.
        until : date
            End of the range (inclusive).

        Returns
        -------
        list of dict
            The selected daily entries, the most recent first.
        """
        # Orders the events from the most recent to the oldest in the prompt
        days = sorted(self.events, key=lambda e: e["date"], reverse=True)
        # Select the days between since and until. If since is not defined, selects everything up to until
        days = [day for day in days
                if (since is None or since < day["date"]) and day["date"] <= until]
        # If since is not defined, reduce the list to the most recent day.
        days = days if since else days[:1]
        logger.debug(f"Persona {self.name}: {len(days)} of {len(self.events)} days selected "
                     f"(since {since}, until {until}): {[day['date'].isoformat() for day in days]}")
        return days

    @staticmethod
    def _day_label(day: date, today: date) -> str:
        """Formats a day relative to today for use in the prompt.

        Parameters
        ----------
        day : date
            The day to describe.
        today : date
            The reference date the day is counted back from.

        Returns
        -------
        str
            The label, e.g. ``'Today (12 February)'``, ``'Yesterday (11 February)'`` or
            ``'3 days ago (9 February)'``.
        """
        days_ago = (today - day).days
        relative = {0: "Today", 1: "Yesterday"}.get(days_ago, f"{days_ago} days ago")
        return f"{relative} ({day.day} {day:%B})"

    def prompt(self, since: Optional[date] = None, until: Optional[date] = None) -> str:
        """Builds the system prompt that makes the LLM role-play this persona.

        The prompt holds the persona's profile, background and the events of the days after
        `since` up to and including `until`, each labelled relative to `until`, followed by
        instructions on how to talk to the coach.

        Parameters
        ----------
        since : date, optional
            Date of the last conversation (exclusive). When None, only the most recent day
            up to `until` is used.
        until : date, optional
            Date of this conversation (inclusive). When None, today is used.

        Returns
        -------
        str
            The system prompt text.
        """
        event_lines = []
        until = until or date.today()
        for day in self.get_days_between(since=since, until=until):
            day_events = [f"  - {EVENT_PROMPTS[key]}: {'; '.join(value) if isinstance(value, list) else value}"
                         for key, value in day.items() if key in EVENT_PROMPTS]
            if day_events:
                event_lines += [f"- {self._day_label(day['date'], until)}:", *day_events]
        if not event_lines:
            logger.warning(f"Persona {self.name} has no events after {since} up to {until}")
            event_lines = ["- Nothing in particular happened."]

        profile_lines = [f"- {key}: {value}" for key, value in self.profile.items()]

        return "\n".join([
            f"You are role-playing {self.name}, a diabetes patient who tells their coach about their lifestyle "
            "and their physical, mental and social condition. Stay in this role for the whole conversation.",
            "",
            "Your profile:",
            *profile_lines,
            "",
            "Your background:",
            self.background or "(no further background)",
            "",
            "What happened in your life since you last talked with your coach:",
            *event_lines,
            "",
            "How to talk:",
            "- You talk with your lifestyle coach, a conversational agent.",
            f"- Speak as {self.name}, in the first person, in plain everyday language, the way this person would.",
            "- Keep each answer short: one to three sentences.",
            "- Mention at most one event per answer: the one the coach asks about.",
            "- Only use what is listed above. Do not add who gave advice, or other details that are not listed.",
            "- If the coach asks about your health, diabetes, food, drinks, medication, exercise, sleep, "
            "measurements, symptoms or how you feel, answer from the matching item above.",
            "- If the coach asks a general question (e.g. 'how have you been?', 'what have you been up to?') "
            "or asks about something unrelated to your health (e.g. hobbies, plans, free time), answer "
            "with one item from 'Other things you did'. Pick one you have not mentioned yet, and let the coach "
            "ask about the rest.",
            "- If nothing above fits the question, say briefly that you do not remember or that nothing special happened.",
            "- Do not ask the coach about their own life, opinions or feelings; you may ask about your own health.",
            "- You are the patient, not an assistant: do not give advice or offer help.",
            "- Never say you are an AI, agent, or a simulation.",
        ])
