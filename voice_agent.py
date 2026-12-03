import os
import re

from dotenv import load_dotenv
import pyaudio
import sounddevice as sd
import assemblyai as aai
from assemblyai.streaming.v3 import (
    BeginEvent,
    RealTimeError,
    RealTimeEvents,
    RealTimeParameters,
    RealTimeTranscriber,
    RealTimeTranscriberOptions,
    TerminationEvent,
    TurnEvent,
)
from openai import OpenAI

load_dotenv()

FRAMES_PER_BUFFER = 800  # 50 ms of audio at 16 kHz
TTS_SAMPLE_RATE = 24000  # Text-to-Speech output: 24 kHz, 16-bit mono PCM

# Set USE_OLLAMA=true in .env to run DeepSeek-R1 locally instead of through LLM Gateway
USE_OLLAMA = os.getenv("USE_OLLAMA", "false").lower() == "true"

SYSTEM_PROMPT = (
    "You are a friendly voice assistant. Your replies are spoken aloud, "
    "so answer in one or two short sentences with no markdown, lists or emoji."
)

class AIVoiceAgent:
    def __init__(self):
        self.assemblyai_api_key = os.environ["ASSEMBLYAI_API_KEY"]

        if USE_OLLAMA:
            # Ollama's OpenAI-compatible endpoint; the API key is required but ignored
            self.llm = OpenAI(base_url="http://localhost:11434/v1/", api_key="ollama")
            self.llm_model = "deepseek-r1:7b"
        else:
            # LLM Gateway is OpenAI-compatible and uses your AssemblyAI API key
            self.llm = OpenAI(
                base_url="https://llm-gateway.assemblyai.com/v1",
                api_key=self.assemblyai_api_key,
            )
            self.llm_model = "deepseek-v4.1-flash"

        # Text-to-Speech settings, reused for every reply
        self.tts_config = aai.TTSConfig(
            voice_id="aai-kyla",  # Kyla
            language="english",
            sample_rate=TTS_SAMPLE_RATE,
        )

        self.streaming_client = None
        self.pyaudio_instance = None
        self.microphone_stream = None
        self.is_streaming = False
        self.is_processing = False
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    def start_transcription(self):
        self.streaming_client = RealTimeTranscriber(
            RealTimeTranscriberOptions(),
            api_key=self.assemblyai_api_key,
        )

        self.streaming_client.on(RealTimeEvents.Begin, self.on_begin)
        self.streaming_client.on(RealTimeEvents.Turn, self.on_turn)
        self.streaming_client.on(RealTimeEvents.Termination, self.on_terminated)
        self.streaming_client.on(RealTimeEvents.Error, self.on_error)

        self.streaming_client.connect(
            RealTimeParameters(
                sample_rate=16000,
                speech_model="assemblyai-stt-3-7-realtime-agent",
            )
        )

        self.pyaudio_instance = pyaudio.PyAudio()
        self.microphone_stream = self.pyaudio_instance.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            input=True,
            frames_per_buffer=FRAMES_PER_BUFFER,
        )

        self.is_streaming = True
        try:
            while self.is_streaming:
                self.streaming_client.stream(
                    self.microphone_stream.read(FRAMES_PER_BUFFER, exception_on_overflow=False)
                )
        except OSError:
            pass  # Microphone stream was closed while stopping

    def stop_transcription(self):
        self.is_streaming = False
        if self.streaming_client:
            self.streaming_client.disconnect(terminate=True)
            self.streaming_client = None
        if self.microphone_stream:
            self.microphone_stream.stop_stream()
            self.microphone_stream.close()
            self.microphone_stream = None
        if self.pyaudio_instance:
            self.pyaudio_instance.terminate()
            self.pyaudio_instance = None

    def on_begin(self, client, event: BeginEvent):
        print(f"\n[Listening... session {event.id}]")

    def on_turn(self, client, event: TurnEvent):
        if not event.transcript or self.is_processing:
            return

        if event.end_of_turn:
            print(f"\nYou: {event.transcript}")
            self.is_processing = True
            self.generate_ai_response(event.transcript)
        else:
            print(f"\r{event.transcript}", end="", flush=True)

    def on_terminated(self, client, event: TerminationEvent):
        print(f"\n[Session ended: {event.audio_duration_seconds} s of audio]")

    def on_error(self, client, error: RealTimeError):
        print(f"\nStreaming error: {error}")

    def generate_ai_response(self, transcript_text):
        # Stop listening while the agent thinks and speaks, so it doesn't hear itself
        self.stop_transcription()
        self.messages.append({"role": "user", "content": transcript_text})

        stream = self.llm.chat.completions.create(
            model=self.llm_model,
            messages=self.messages,
            stream=True,
        )

        reply = ""
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                reply += chunk.choices[0].delta.content

        # DeepSeek-R1 can return its reasoning inside <think> tags; never speak it
        reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
        print(f"Agent: {reply}")

        self.messages.append({"role": "assistant", "content": reply})
        self.speak(reply)

        self.is_processing = False
        self.start_transcription()

    def speak(self, text):
        with aai.TTSSession(self.tts_config, api_key=self.assemblyai_api_key) as session:
            with sd.RawOutputStream(
                samplerate=TTS_SAMPLE_RATE, channels=1, dtype="int16"
            ) as speaker:
                for chunk in session.speak(text):  # raw 24 kHz 16-bit mono PCM
                    speaker.write(chunk)  # plays while the rest is still arriving

    def run(self):
        backend = "Ollama (local)" if USE_OLLAMA else "LLM Gateway"
        print(f"Starting voice agent: {self.llm_model} via {backend}. Press Enter to stop.")
        greeting = "Hi! I'm your DeepSeek voice assistant. What can I help you with?"
        print(f"Agent: {greeting}")
        self.speak(greeting)
        try:
            self.start_transcription()
            # After the first reply, listening restarts on a background thread,
            # so keep the main thread alive until you press Enter
            input()
        except KeyboardInterrupt:
            print("\nShutting down...")
        finally:
            self.stop_transcription()


if __name__ == "__main__":
    AIVoiceAgent().run()
