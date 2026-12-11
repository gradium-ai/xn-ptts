"""A LiveKit voice agent whose speech runs on this machine.

Phonon speaks and Graphon listens, both served by `ptts-ws-server`, which speaks the
Gradium API's WebSocket protocol, so the Gradium plugin talks to it as it would to the
cloud. The LLM is any OpenAI-compatible server, such as llama.cpp's `llama-server`.

    uv run agent.py console   # talk to it with this computer's microphone and speaker
    uv run agent.py dev       # join rooms on a LiveKit server, for the playground

See README.md for the servers to start first.
"""

import os

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    TurnHandlingOptions,
    cli,
    tts,
)
from livekit.plugins import gradium, openai, silero

SPEECH_SERVER = os.environ.get("PTTS_SERVER", "ws://localhost:8080")
TTS_URL = os.environ.get("PTTS_TTS_URL", f"{SPEECH_SERVER}/speech/tts")
ASR_URL = os.environ.get("PTTS_ASR_URL", f"{SPEECH_SERVER}/speech/asr")
# The local server takes no key, but the plugin wants one.
API_KEY = os.environ.get("GRADIUM_API_KEY", "local")
# A voice of the server's catalog, by name ("Zoey") or voice ID; unset, the plugin's default.
VOICE = os.environ.get("PHONON_VOICE")
LLM_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8082/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "local")

INSTRUCTIONS = (
    "You are a friendly voice assistant running entirely on the user's computer. "
    "Your answers are spoken aloud, so keep them short, one or two sentences, "
    "and never use markdown, lists, emojis or special characters."
)

server = AgentServer()


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


@server.rtc_session()
async def entrypoint(ctx: JobContext) -> None:
    session = AgentSession(
        stt=gradium.STT(model_endpoint=ASR_URL, api_key=API_KEY),
        llm=openai.LLM(base_url=LLM_URL, api_key="local", model=LLM_MODEL),
        # The server speaks only at a flush, so LiveKit's adapter sends one sentence at a time.
        tts=tts.StreamAdapter(
            tts=gradium.TTS(model_endpoint=TTS_URL, api_key=API_KEY, voice=VOICE)
        ),
        # Graphon's voice activity heads end the turn; Silero only lets the user interrupt.
        vad=ctx.proc.userdata["vad"],
        turn_handling=TurnHandlingOptions(turn_detection="stt"),
    )
    await session.start(agent=Agent(instructions=INSTRUCTIONS), room=ctx.room)
    session.generate_reply(instructions="Greet the user in one short sentence.")


if __name__ == "__main__":
    cli.run_app(server)
