from faster_whisper import WhisperModel
from llama_cpp import Llama
import sounddevice as sounddevice
import numpy as np
from scipy.io.wavfile import write
import wave
import logging
from piper import PiperVoice
from config import (
    LLM_GPU_LAYERS,
    LLM_MODEL_PATH,
    PIPER_MODEL_PATH,
    STT_COMPUTE_TYPE,
    STT_DEVICE,
    WHISPER_MODEL_PATH,
)


logger = logging.getLogger(__name__)
logging.basicConfig(filename='myapp.log',
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    level=logging.INFO
)

# def main():
#     logging.basicConfig(filename='myapp.log',
#  level=logging.INFO)
#     logger.info('Started')
#     mylib.do_something()
#     logger.info('Finished')

# if __name__ == '__main__':
#     main()
    
def main():
    # Inicaliza os modelos
    logger.info('Carregando whisper')
    
    model = WhisperModel(
        "small",
        device=STT_DEVICE,
        compute_type=STT_COMPUTE_TYPE,
        download_root=str(WHISPER_MODEL_PATH),
    )
    
    logger.info('Finalizado whisper')

    logger.info('Carregando piper')
    voice = PiperVoice.load(str(PIPER_MODEL_PATH))
    logger.info('Finalizado piper')
    
    # separar essa parte para outro núcleo
    logger.info('Carregando modelo')
    llm = Llama(
        model_path=str(LLM_MODEL_PATH),
        # O Gemma 4 usa bastante memória no cache SWA. Começamos com uma
        # configuração conservadora para evitar falha do backend Metal.
        n_ctx=1024,
        n_batch=128,
        n_gpu_layers=LLM_GPU_LAYERS,
        verbose=False,
    )
    logger.info('Finalizado modelo')

    # grava voz
    frequecy = 16000
    number_channels = 1
    duration = 4.0

    while True:
        input("Press ENTER to start: ") 
        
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

        palavra_finalizacao = "stop"
        
        # mostra o que voltou do modelo
        for segment in segments:
            texto += ("%s" % (segment.text))
            
        if palavra_finalizacao in texto.lower():
            break

        print("[%.2fs -> %.2fs]" % (segment.start, segment.end), texto)

        logger.info('Iniciando completion (resposta)')

        # espera a inicialização da llm  pra continuar exxecutando o processo 
        ai_response = llm.create_chat_completion(
            messages=[
                {
                    "role": "system",
                    "content": "Você está rodando localmente em um script Python. "
                    "Responda em português, sem pontuação, com uma frase curta, "
                    "pois sua resposta será falada por um modelo TTS. "
                    "Se o input parecer sem sentido, diga apenas não entendi pode repetir. "
                    "Não repita o que foi dito.",
                },
                {
                    "role": "user",
                    "content": texto,
                }
            ],
            max_tokens=256,
        )
        logger.info('Finalizada completion (resposta)')

        print("====== Resposta ======")
        audio_chunks = []
        
        message = ai_response["choices"][0]["message"]["content"]
        
        
        print(f"Resposta: {message}")
        
        logger.info('Sintetizando voz')
        for chunk in voice.synthesize(message): # type: ignore
            audio_chunks.append(chunk.audio_int16_bytes)
        logger.info('Finalizada sintetizacao voz')

        audio_bytes = b"".join(audio_chunks)
        audio_array = np.frombuffer(audio_bytes, dtype=np.int16)

        logger.info('Iniciando audio')
        sounddevice.play(audio_array, samplerate=voice.config.sample_rate) 
        sounddevice.wait()
        logger.info('Finalizado audio')
        
if __name__ == "__main__":
    main()
