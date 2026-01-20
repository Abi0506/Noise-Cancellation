import os
import time
import queue
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch
import noisereduce as nr

# -------------------------
# Settings
# -------------------------
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SEC = 0.5
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_SEC)

OUTPUT_DIR = "chunks"
os.makedirs(OUTPUT_DIR, exist_ok=True)

PROCESS_EVERY_SEC = 5
MIN_AUDIO_SEC = 2.0

VAD_THRESHOLD = 0.3

# Padding improves STT quality (don’t cut first/last words)
PAD_START_MS = 150
PAD_END_MS = 250

# Merge small gaps between words
MERGE_GAP_MS = 300

audio_queue = queue.Queue()

# -------------------------
# Load Silero VAD
# -------------------------
vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    trust_repo=True
)

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = vad_utils


# -------------------------
# Helpers
# -------------------------
def callback(indata, frames, time_info, status):
    if status:
        print(status)
    audio_queue.put(indata.copy())


def normalize_audio_rms(audio, target_rms=0.1):
    """Better than peak normalization for speech consistency"""
    if len(audio) == 0:
        return audio

    rms = np.sqrt(np.mean(audio**2))
    if rms < 1e-8:
        return audio

    gain = target_rms / rms
    audio = audio * gain

    # safety clip
    audio = np.clip(audio, -1.0, 1.0)
    return audio


def noise_filter(audio, sr=16000):
    if len(audio) == 0:
        return audio
    if np.max(np.abs(audio)) < 1e-6:
        return audio

    cleaned = nr.reduce_noise(y=audio, sr=sr)
    cleaned = np.nan_to_num(cleaned)
    return cleaned


def merge_close_segments(segments, sr, max_gap_ms=300):
    """Merge segments if silence gap between them is small"""
    if not segments:
        return []

    max_gap = int(sr * max_gap_ms / 1000)
    merged = [segments[0]]

    for seg in segments[1:]:
        prev = merged[-1]
        if seg["start"] - prev["end"] <= max_gap:
            prev["end"] = seg["end"]
        else:
            merged.append(seg)

    return merged


def add_padding(segments, sr, pad_start_ms=150, pad_end_ms=250, max_len=None):
    pad_start = int(sr * pad_start_ms / 1000)
    pad_end = int(sr * pad_end_ms / 1000)

    padded = []
    for seg in segments:
        start = max(0, seg["start"] - pad_start)
        end = seg["end"] + pad_end
        if max_len is not None:
            end = min(max_len, end)
        padded.append({"start": start, "end": end})

    return padded


# -------------------------
# Main Real-time Processing
# -------------------------
def run_realtime():
    buffer_audio = np.array([], dtype=np.float32)
    chunk_index = 0
    last_process_time = time.time()

    print("🎤 Listening... Speak now! (CTRL+C to stop)")

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback
    ):
        while True:
            block = audio_queue.get()
            block = block.squeeze()

            buffer_audio = np.concatenate([buffer_audio, block])

            now = time.time()

            # process buffer every 2 sec
            if (now - last_process_time) >= PROCESS_EVERY_SEC:
                last_process_time = now

                if len(buffer_audio) < int(MIN_AUDIO_SEC * SAMPLE_RATE):
                    continue

                wav_tensor = torch.tensor(buffer_audio, dtype=torch.float32)

                speech_timestamps = get_speech_timestamps(
                    wav_tensor,
                    vad_model,
                    sampling_rate=SAMPLE_RATE,
                    threshold=VAD_THRESHOLD
                )

                if not speech_timestamps:
                    print("No speech detected yet...")
                    buffer_audio = buffer_audio[-SAMPLE_RATE:]
                    continue

                # Improve quality:
                speech_timestamps = merge_close_segments(speech_timestamps, SAMPLE_RATE, MERGE_GAP_MS)
                speech_timestamps = add_padding(
                    speech_timestamps,
                    SAMPLE_RATE,
                    PAD_START_MS,
                    PAD_END_MS,
                    max_len=len(buffer_audio)
                )

                print("Speech detected! Saving chunk...")

                speech_audio = []
                for seg in speech_timestamps:
                    start = seg["start"]
                    end = seg["end"]
                    speech_audio.append(buffer_audio[start:end])

                speech_audio = np.concatenate(speech_audio)

                # Clean + normalize
                speech_audio = noise_filter(speech_audio, SAMPLE_RATE)
                speech_audio = normalize_audio_rms(speech_audio, target_rms=0.12)

                out_path = os.path.join(OUTPUT_DIR, f"chunk_{chunk_index}.wav")
                sf.write(out_path, speech_audio, SAMPLE_RATE)

                print(f"Saved: {out_path}")

                chunk_index += 1
                buffer_audio = np.array([], dtype=np.float32)


if __name__ == "__main__":
    run_realtime()
