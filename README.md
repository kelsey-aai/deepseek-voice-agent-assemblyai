# DeepSeek voice agent with AssemblyAI (Python)

Companion code for the AssemblyAI tutorial [Build an AI voice agent with DeepSeek and AssemblyAI](https://www.assemblyai.com/blog/build-ai-voice-agent-deepseek-assemblyai).

A voice agent you talk to from your terminal:

- **Speech-to-text:** AssemblyAI-STT-3.7-Realtime-Agent transcribes your microphone and detects when you finish a turn.
- **LLM:** DeepSeek V4.1 Flash (`deepseek-v4.1-flash`) through AssemblyAI's OpenAI-compatible [LLM Gateway](https://www.assemblyai.com/docs/llm-gateway/overview), or DeepSeek-R1 (`deepseek-r1:7b`) locally through Ollama.
- **Text-to-speech:** AssemblyAI-TTS-1 speaks the reply with the `aai-kyla` voice, streaming 24 kHz PCM audio as it arrives.

One AssemblyAI API key covers all three when you use LLM Gateway.

## Quick start

1. Install PortAudio (needed by PyAudio):

   ```bash
   # macOS
   brew install portaudio
   # Debian/Ubuntu
   sudo apt install portaudio19-dev
   ```

2. Clone the repo and install the dependencies:

   ```bash
   git clone https://github.com/kelsey-aai/deepseek-voice-agent-assemblyai.git
   cd deepseek-voice-agent-assemblyai
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Configure your key:

   ```bash
   cp .env.example .env
   # then set ASSEMBLYAI_API_KEY in .env
   ```

4. Run the agent, then speak. Press Enter to stop.

   ```bash
   python voice_agent.py
   ```

Use headphones so the agent doesn't hear itself.

## Run DeepSeek locally with Ollama

```bash
ollama pull deepseek-r1:7b
```

Then set `USE_OLLAMA=true` in `.env`. Speech-to-text and text-to-speech still use your AssemblyAI key. DeepSeek-R1 can return its reasoning inside `<think>` tags; the agent strips them before speaking.

## Requirements

- Python 3.9+
- `assemblyai` 1.10.1 or newer (the release with the AssemblyAI-STT-3.7 model IDs and the Text-to-Speech client)
- A microphone and speakers

## Docs

- [Streaming speech-to-text](https://www.assemblyai.com/docs/streaming)
- [LLM Gateway available models](https://www.assemblyai.com/docs/llm-gateway/available-models)
- [Text-to-speech voices](https://www.assemblyai.com/docs/tts/voices)
