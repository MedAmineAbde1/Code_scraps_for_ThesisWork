# collect live voice input
#
# Terminal 1:
# whisper_live_server --port 9090 --backend faster_whisper
#
# Terminal 2:
# python live.py
from pathlib import Path
from whisper_live.client import TranscriptionClient
from datetime import datetime

VOICE_DIR = Path(__file__).resolve().parent
SOURCES_DIR = VOICE_DIR.parent
TASK_DIR = VOICE_DIR.parent.parent

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

OUTPUT_DIR = VOICE_DIR/"recordings" 
RECORDING_FILE = OUTPUT_DIR / f"recording_{timestamp}.wav"
TRANSCRIPTION_FILE = OUTPUT_DIR / f"transcription_{timestamp}.srt"

Task_file = TASK_DIR/"task.txt"
from datetime import datetime



client = TranscriptionClient(
    "localhost", # otherwose the ip addresse of the maschine
    9090, # the number of port could be anything otherwise
    model= "base", # is the same otherwise 
    use_vad= True,
    save_output_recording= True,
    output_recording_filename= str(RECORDING_FILE)
    #output_transcription_path= str(TRANSCRIPTION_FILE) # optional kein muss 
)

try:
    print("Listening... Press CTRL+C to stop.")
    transcript = client()

    if transcript:
        with open(Task_file, "w", encoding="utf-8") as file:
            file.write(transcript)

        print(f"Transcript saved to: {Task_file}")
    else:
        print("No transcription was returned.")

except KeyboardInterrupt:
    print("\nRecording stopped.")

except Exception as error:
    print(f"An error occurred: {error}")
