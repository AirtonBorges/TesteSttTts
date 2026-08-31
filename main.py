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
                    "Responda em português."
                    "Sua resposta será falada por um modelo TTS. adicione pontuações onde necessário, e adicione silabas nas siglas"
                    "Se o input parecer sem sentido, diga apenas não entendi pode repetir. "
                    "Informações sobre o curso de engenharia da computação da univali: "
                    "A Univali oferece o curso de Engenharia de Computação no Campus Professor Edison Villela, em Itajaí (SC), na modalidade presencial, com aulas no período matutino/integral, duração de 10 semestres e carga horária total de 3.750 horas. O curso tem conceito 4 no MEC e nota 4 no ENADE, e forma profissionais com sólida base em engenharia e computação, aptos a atuar de forma ética no desenvolvimento de sistemas computacionais e embarcados, controle de processos, automação e integração entre software e hardware. O corpo docente conta com experiência profissional e qualificação acadêmica, e o curso se integra a programas de pós-graduação como especialização e mestrado na área. Os alunos têm acesso a laboratórios de ensino e pesquisa, participam de projetos interdisciplinares com outros cursos e com a comunidade, e podem transformar projetos pessoais em negócios por meio do Uniinova. O curso ainda oferece aulas de inglês gratuitas e desconto para quem estuda no Univali Idiomas."
                    "A mensalidade mínima é de R$ 829,20 e a sugerida é de R$ 1.769,44, com referência ao período 2026/1. A coordenação do curso é feita por Felipe Viel, com sede na Rua Uruguai, 458, Centro, Itajaí, e contato pelo telefone (47) 3341-7987 ou pelo e-mail engcomp@univali.br. O curso está vinculado à Escola Politécnica da universidade, que reúne as áreas Ambiental, Tecnologias de Comunicação e Informação, Engenharias e Design."
                    "Não repita o que foi dito.",
                },
                {
                    "role": "user",
                    "content": texto,
                }
            ],
            max_tokens=2048,
        )
        logger.info('Finalizada completion (resposta)')

        print("====== Resposta ======")
        audio_chunks = []
        
        message = ai_response["choices"][0]["message"]["content"] # type: ignore
        
        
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
