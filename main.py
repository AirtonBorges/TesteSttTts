from faster_whisper import WhisperModel
from llama_cpp import Llama
import sounddevice as sounddevice
import numpy as np
from scipy.io.wavfile import write
import wave
from piper import PiperVoice


def main():
    # Inicaliza os modelos
    model = WhisperModel("small", device="cpu", compute_type="int8")
    voice = PiperVoice.load("pt_BR-faber-medium.onnx")
    llm = Llama(
        model_path="C:/Users/airto/.lmstudio/models/lmstudio-community/gemma-3-4b-it-GGUF/gemma-3-4b-it-Q4_K_M.gguf",
        # n_gpu_layers=-1, # Uncomment to use GPU acceleration
        # seed=1337, # Uncomment to set a specific seed
        n_ctx=2048,
        verbose=False,
    )


    # grava voz
    frequecy = 16000
    number_channels = 1
    duration = 4.0

    print("gravando...")
    myrecording = sounddevice.rec(int(duration * frequecy), samplerate=frequecy, channels=number_channels)
    sounddevice.wait()
    print("finalizado gravação...")

    print("Saved to recorded_audio.mp3")

    # ajusta array do audio
    myrecording = myrecording.squeeze()
    myrecording = np.ascontiguousarray(myrecording, dtype=np.float32)

    # passa array do audio para o modelo
    segments, info = model.transcribe(myrecording, beam_size=5)

    # mostra precisao
    print(
        "Linguagem detectada '%s' com probabilidade %f"
        % (info.language, info.language_probability)
    )

    texto = ""

    # mostra o que voltou do modelo
    for segment in segments:
        texto += ("%s" % (segment.text))

    print("[%.2fs -> %.2fs]" % (segment.start, segment.end), texto)

    string = llm.create_chat_completion(
        messages=[
            {
                "role": "user",
                "content": texto,
            },
            {
                "role": "system",
                "content": f"seja sempre consiso, responda o mais objetivamente possível. você está rodando localmente, numa maquina windows em um script python. não gere pontuação, você vai gerar uma frase que vai ser falada por um modelo de tts"
            }
        ],
        max_tokens=4096,
    )

    print("====== Resposta ======")
    audio_chunks = []

    for chunk in voice.synthesize(string["choices"][0]["message"]["content"]): # type: ignore
        audio_chunks.append(chunk.audio_int16_bytes)

    audio_bytes = b"".join(audio_chunks)
    audio_array = np.frombuffer(audio_bytes, dtype=np.int16)

    sounddevice.play(audio_array, samplerate=voice.config.sample_rate)
    sounddevice.wait()
if __name__ == "__main__":
    main()
