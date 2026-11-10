"""Whisper 실습 | 데이터 → 모델 → 예측 비교

AI_Models_LocalWhisper.ipynb 와 같은 흐름의 스크립트다.
프리트레인 추론만 한다. fine-tune은 하지 않는다.

  1. data/audio/ 샘플 준비 (jfk.flac)
  2. Whisper tiny / base 로드
  3. jfk.flac 를 두 모델로 전사하고 속도·문장 비교
  4. meeting_sample.mp3 (또는 my.*) 를 base로 전사

필요 패키지: openai-whisper torch soundfile pandas matplotlib
FFmpeg가 PATH에 있어야 한다.

실행:
    python AI_Models_LocalWhisper.py
"""

from __future__ import annotations

import math
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "audio"
JFK_URL = "https://github.com/openai/whisper/raw/main/tests/jfk.flac"
MODELS = ["tiny", "base"]  # 필요하면 "small" 추가
MEETING_CANDIDATES = [
    "meeting_sample.mp3",
    "my.wav",
    "my.mp3",
    "my.m4a",
    "my.flac",
]


def ensure(pkgs: list[str]) -> None:
    """없는 패키지만 설치한다."""
    missing = []
    for pkg in pkgs:
        mod = {"openai-whisper": "whisper"}.get(pkg, pkg)
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])


def prepare_audio() -> Path:
    """영어 샘플 jfk.flac 를 받고, 로딩 확인용 톤 wav 를 만든다."""
    DATA.mkdir(parents=True, exist_ok=True)

    dest = DATA / "jfk.flac"
    if dest.exists():
        print("exists:", dest.name)
    else:
        print("download:", dest.name)
        urllib.request.urlretrieve(JFK_URL, dest)

    smoke = DATA / "smoke_tone.wav"
    if not smoke.exists():
        fr = 16000
        with wave.open(str(smoke), "w") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(fr)
            for i in range(fr):
                val = int(1000 * math.sin(2 * math.pi * 440 * i / fr))
                handle.writeframes(struct.pack("<h", val))
        print("wrote", smoke.name)

    print("files:", sorted(p.name for p in DATA.iterdir()))
    return dest


def load_models():
    """tiny, base 를 올린다. GPU가 있으면 cuda, 없으면 cpu."""
    import torch
    import whisper

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)

    loaded = {}
    for name in MODELS:
        t0 = time.perf_counter()
        loaded[name] = whisper.load_model(name, device=device)
        print(f"loaded {name:6} in {time.perf_counter() - t0:.1f}s")
    return loaded


def transcribe_compare(loaded, audio_path: Path):
    """같은 오디오를 각 모델에 넣어 텍스트와 걸린 시간을 모은다."""
    import pandas as pd

    rows = []
    for name, model in loaded.items():
        t0 = time.perf_counter()
        result = model.transcribe(str(audio_path), fp16=False)
        elapsed = time.perf_counter() - t0
        text = (result.get("text") or "").strip()
        rows.append({
            "model": name,
            "seconds": round(elapsed, 2),
            "text": text,
            "n_chars": len(text),
            "language": result.get("language"),
        })
        print(f"\n=== {name} ({elapsed:.2f}s) ===")
        print(text)

    df = pd.DataFrame(rows)
    print("\n", df.to_string(index=False), sep="")
    return df


def plot_latency(df) -> Path:
    """모델별 전사 시간을 막대그래프로 저장한다."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(df["model"], df["seconds"], color=["#4C78A8", "#F58518"][: len(df)])
    ax.set_ylabel("seconds")
    ax.set_title("Whisper transcribe latency")
    for i, value in enumerate(df["seconds"]):
        ax.text(i, value, f"{value}s", ha="center", va="bottom")
    fig.tight_layout()

    out = DATA / "whisper_latency.png"
    fig.savefig(out, dpi=120)
    print("saved", out)

    print("\nside-by-side text")
    for _, row in df.iterrows():
        print(f"[{row['model']}] {row['text']}")
    return out


def transcribe_meeting(loaded) -> None:
    """회의록 샘플 하나를 base(없으면 tiny)로 전사한다.

    파일은 아래 순서에서 먼저 있는 것만 쓴다.
      meeting_sample.mp3, my.wav, my.mp3, my.m4a, my.flac
    언어는 지정하지 않는다. 한국어 샘플이면 lang 이 ko 여야 한다.
    정답 대본은 data/audio/meeting_sample.txt 와 비교하면 된다.
    """
    mine = None
    for name in MEETING_CANDIDATES:
        path = DATA / name
        if path.exists():
            mine = path
            break

    if mine is None:
        print("아직 내 파일 없음 → data/audio/my.wav 등을 넣어보세요")
        return

    model = loaded.get("base") or loaded["tiny"]
    which = "base" if "base" in loaded else "tiny"
    print(f"\n=== meeting ({which}) {mine.name} ===")
    result = model.transcribe(str(mine), fp16=False)
    print("file:", mine)
    print("text:", (result.get("text") or "").strip())
    print("lang:", result.get("language"))


def main() -> None:
    ensure(["openai-whisper", "torch", "soundfile", "pandas", "matplotlib"])
    audio_path = prepare_audio()
    loaded = load_models()
    df = transcribe_compare(loaded, audio_path)
    plot_latency(df)
    transcribe_meeting(loaded)


if __name__ == "__main__":
    main()
