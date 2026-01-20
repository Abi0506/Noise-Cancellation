import sounddevice as sd
import soundfile as sf

SAMPLE_RATE = 16000   
DURATION = 5          
OUTPUT_FILE = "input.wav"

print(f"Recording for {DURATION} seconds... Speak now!")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

sf.write(OUTPUT_FILE, audio, SAMPLE_RATE)

print(f"Saved voice audio as: {OUTPUT_FILE}")
