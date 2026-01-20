import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr
import torch
import os

vad_model, vad_utils = torch.hub.load(
    repo_or_dir="snakers4/silero-vad",
    model="silero_vad",
    force_reload=False,
    trust_repo=True
)

(get_speech_timestamps,
 save_audio,
 read_audio,
 VADIterator,
 collect_chunks) = vad_utils


def load_audio(file_path, target_sr=16000):
    audio, sr = librosa.load(file_path, sr=target_sr, mono=True)
    return audio, target_sr


def detect_speech(audio, sr=16000):
    wav = torch.tensor(audio, dtype=torch.float32)

    speech_timestamps = get_speech_timestamps(
        wav,
        vad_model,
        sampling_rate=sr,
        threshold=0.3,  # ✅ IMPORTANT
        min_speech_duration_ms=200,
        min_silence_duration_ms=300
    )
    return speech_timestamps


def remove_silence(audio, speech_timestamps):
    speech_audio = []
    for seg in speech_timestamps:
        start = seg["start"]
        end = seg["end"]
        speech_audio.append(audio[start:end])

    return np.concatenate(speech_audio) if len(speech_audio) > 0 else np.array([])


def noise_filter(audio, sr=16000):
    if len(audio) == 0:
        return audio
    if np.max(np.abs(audio)) < 1e-6:
        return audio

    cleaned = nr.reduce_noise(y=audio, sr=sr)
    cleaned = np.nan_to_num(cleaned)
    return cleaned


def normalize_audio(audio, target_peak=0.95):
    if len(audio) == 0:
        return audio
    peak = np.max(np.abs(audio))
    if peak == 0:
        return audio
    return audio * (target_peak / peak)


def chunk_audio(audio, sr=16000, chunk_sec=15):
    chunk_size = int(chunk_sec * sr)
    chunks = []
    for i in range(0, len(audio), chunk_size):
        chunk = audio[i:i + chunk_size]
        if len(chunk) > 0:
            chunks.append(chunk)
    return chunks


def process_audio(file_path, output_dir="chunks", chunk_sec=15):
    os.makedirs(output_dir, exist_ok=True)

    audio, sr = load_audio(file_path)

    print("Audio length:", len(audio))

    speech_segments = detect_speech(audio, sr)
    print("Speech Segments:", speech_segments)

    speech_only = remove_silence(audio, speech_segments)
    print("Speech-only length:", len(speech_only))

    denoised = noise_filter(speech_only, sr)
    normalized = normalize_audio(denoised)

    chunks = chunk_audio(normalized, sr, chunk_sec)
    print("Total chunks:", len(chunks))

    saved_files = []
    for i, chunk in enumerate(chunks):
        out_path = f"{output_dir}/chunk_{i}.wav"
        sf.write(out_path, chunk, sr)
        saved_files.append(out_path)

    return saved_files


files = process_audio("input.wav", output_dir="chunks", chunk_sec=10)

print("Saved chunks:")
for f in files:
    print(f)