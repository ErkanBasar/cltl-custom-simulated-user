"""A simulated user that interacts with an agent,
such as the DayInterviewer, with the knowledge of an
example day.
"""
import logging
from datetime import date
from openai import OpenAI
from typing import Optional

from cltl.simulated_user.api import SimulatedUser
from cltl.simulated_user.persona import load_persona, Persona

logger = logging.getLogger(__name__)

_DEFAULT_HOST = "http://localhost:8080"
# TODO: Choose a bigger better model, running on HPC
_DEFAULT_MODEL ="Qwen/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
_DEFAULT_NAME = "Stranger"
_DEFAULT_TEMPERATURE = 0.3
NR_OF_HISTORY_TURNS = 13 # 12 past utterances + the last agent utterance

def _get_date(config, key: str) -> Optional[date]:
    """Reads a date from the configuration.

    Parameters
    ----------
    config : ConfigurationContainer
        The configuration section to read the date from.
    key : str
        Name of the configuration entry holding the date as ``YYYY-MM-DD``.

    Returns
    -------
    date or None
        The configured date, or None when the entry is missing or empty.
    """
    value = config.get(key) if key in config else ""
    return date.fromisoformat(value) if value else None

class SimulatedUserImpl(SimulatedUser):
    @classmethod
    def from_config(cls, config_manager):
        config = config_manager.get_config("cltl.simulated_user")
        human = config.get("human") if "human" in config else _DEFAULT_NAME
        personas_file = config.get("personas_file") if "personas_file" in config and config.get("personas_file") else ''
        persona_obj = load_persona(personas_file, name=human) if personas_file else None

        return cls(model=config.get("model") if "model" in config else _DEFAULT_MODEL,
                   host=config.get("host") if "host" in config else _DEFAULT_HOST,
                   temperature=config.get_float("temperature") if "temperature" in config else _DEFAULT_TEMPERATURE,
                   api_key=config.get("api_key") if "api_key" in config else None,
                   name=human,
                   persona=Persona.from_dict(persona_obj) if persona_obj else None,
                   today=_get_date(config, "current_date"),
                   last_time=_get_date(config, "last_time"),
                   instruct=config.get("instruction") if "instruction" in config else None)

    def __init__(self, model: str = _DEFAULT_MODEL,
                 host: str = _DEFAULT_HOST,
                 temperature : float = _DEFAULT_TEMPERATURE,
                 api_key: str = None,
                 name:str = _DEFAULT_NAME,
                 persona: Optional[Persona] = None,
                 today: Optional[date] = None,
                 last_time: Optional[date] = None,
                 instruct: str = None):
        """
        Parameters
        ----------
        model : str
            Name of the model. llama-server serves a single model and ignores this,
            it is used to label the detections.
        host : str
            Address of the llama-server, e.g. "http://localhost:9009".
        api_key : str
            API key, only needed if llama-server was started with --api-key.
        name: str
            Name of the simulated user
        """
        self._client = OpenAI(base_url=f"{host.rstrip('/')}/v1", api_key=api_key or "no-key")
        self._model = model
        self.name = name
        self.persona = persona
        self.today = today
        self.last_time = last_time
        self._temperature = temperature
        self._instruct_basics = f"""
            You are {self.name}. You are a human and you have a conversation with a conversational agent.
            You are a human user, not an assistant: keep your answers short.
            You can also ask questions to the agent.
            """
        self.instruction = instruct
        self.history = []
        logger.info(f"Simulated user initiated. \nName: {self.name} \nPersona: {self.persona.name}"
                    f"\nCurrent Date: {self.today} \nLast Time Spoken: {self.last_time}")

    def respond(self, agent_utterance):
        """The answer of the LLM to an utterance of the agent, with the knowledge of the day."""
        instructions = [self._instruct_basics]
        if self.instruction:
            instructions.append(self.instruction)
        if self.persona:
            instructions.append(self.persona.prompt(since=self.last_time, until=self.today))
        # Insert the agent utterance to the history
        self.history.append({"role": "user", "content": agent_utterance})
        messages = ([{"role": "system", "content": "\n".join(instructions)}]
                    + self.history[-NR_OF_HISTORY_TURNS:])
        response = self._client.chat.completions.create(model=self._model, messages=messages,
                                                        temperature=self._temperature, max_tokens=100)
        answer = response.choices[0].message.content.strip()
        # Insert the simulated-user utterance to the history
        self.history.append({"role": "assistant", "content": answer})
        return answer
