# convert audio into text
from faster_whisper import WhisperModel
import torch 
from pathlib import Path

# Paths

VOICE_DIR = Path(__file__).resolve().parent
#SOURCES_DIR = VOICE_DIR.parent
INPUT_DIR = VOICE_DIR.parent.parent 


audio_file = VOICE_DIR /"recordings"/ "recording.wav"
output_file = INPUT_DIR / "task.txt"

#models

model_list = [
    "tiny" ,   #very fast , lower accurasy
    "base" ,   #small,reasonably fast
    "small",   #better accuracy
    "medium",  #more accuracy, requires more resources
    "large-v3",#high accuracy, resource-intensive 
    "turbo"    #Fast,high-quality transcription
]
#device

device = "cuda" if torch.cuda.is_available() else "cpu"
device = "cpu"
#device = "cuda"

#computer type 
compute_type_list = ["int8",        # Uses 8-bit integer calculations; saves memory(cpu)
                "float16",     # Uses 16-bit floating-point calculations(gpu)
                "float32",     # Uses 32-bit floating-point calculations(gpu)
                "int8_float16" # Combines integer and floating-point calculations
                ]
# 1. Load model
#compute_type = "float16" if device == "cuda" else "int8" # maybe later

model = WhisperModel("base",device="cpu",compute_type="int8")

# 2. Transcribe audio
if not audio_file.exists():
    raise FileNotFoundError(f"Audio file not found : {audio_file}")
segments ,info = model.transcribe(
                str(audio_file),
                beam_size= 5 ,
                vad_filter=True ,
                word_timestamps= False
                )

text = " ".join(segment.text for segment in segments)
meta_data = f"""==================================================
TRANSCRIPTION METADATA
==================================================
Source: voice-transcription
Language: {info.language}
Language probability: {info.language_probability:.2f}

==================================================
TRANSCRIPTION
==================================================

"""
# 4. Save transcription
output_file.write_text( meta_data + text , encoding= "utf-8")