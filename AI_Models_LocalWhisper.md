# Whisper 실습 정리 | AI Models

> 목표: 음성 데이터 → Whisper 모델 로드 → **전사(예측)** → 모델별 비교  
> 관련: [LocalWhisper Docs — AI Models](https://localwhisper.ai/docs/models/) · OpenAI Whisper  
> 노트북: `AI_Models_LocalWhisper.ipynb`

---

## 1. 무엇을 했나

| 단계 | 내용 |
|------|------|
| 데이터 | 샘플 음성(영어 짧은 클립) 다운로드 |
| 모델 | Whisper `tiny` / `base` 로드 |
| 예측 | 음성을 텍스트로 전사 (inference) |
| 비교 | 속도 · 결과 텍스트 · 모델 크기 |

학습(fine-tune)까지는 이번 범위에서 빼고,  
**프리트레인 모델로 예측·비교**하는 흐름에 집중.

---

## 2. Whisper가 뭐길래

- OpenAI 오픈소스 **ASR** (Automatic Speech Recognition)
- 다국어 대량 음성으로 학습된 **이미 학습된 모델**을 가져다 씀
- LocalWhisper도 같은 Whisper 계열을 **로컬**에서 돌리는 앱

| Model  | Size (대략) | 속도     | 언제 쓰나        |
|--------|-------------|----------|------------------|
| tiny   | ~75 MB      | 가장 빠름 | 빠른 테스트      |
| base   | ~150 MB     | 빠름     | 일상 / 밸런스    |
| small  | ~500 MB     | 보통     | 정확도 ↑        |
| medium | ~1.5 GB     | 느림     | 고정확도         |

→ 실습 기본값: **tiny**(빠른 확인) + **base**(비교용)

---

## 3. 파이프라인 (노트북과 동일)

```
audio (.wav/.mp3)
    ↓
WhisperModel.encode / decode
    ↓
text 예측 (transcription)
    ↓
모델별 latency · text 비교
```

핵심 API 느낌:

```python
import whisper
model = whisper.load_model("tiny")   # or "base"
result = model.transcribe("sample.wav")
print(result["text"])
```

---

## 4. 실험에서 볼 것

1. **같은 오디오**를 tiny / base에 넣었을 때 텍스트가 얼마나 다른지
2. **처리 시간** 차이 (CPU면 tiny가 확실히 빠름)
3. 짧은 문장 vs 조금 긴 문장에서 실수 패턴

### 예상 경향

|            | tiny        | base           |
|------------|-------------|----------------|
| 속도       | 빠름        | 조금 느림      |
| 짧은 영어  | 대체로 OK   | 더 안정적      |
| 고유명사   | 틀리기 쉬움 | 상대적으로 낫다 |

---

## 5. LocalWhisper 문서와 연결

문서 기준 추천과 실습 선택이 맞음:

- 대부분 → **base**
- 빠른 실험 / 저사양 → **tiny**
- Apple Silicon + 정확도 → medium (이번 CPU 실습에선 생략 가능)

**프라이버시 포인트:** 추론을 내 PC에서 돌리면 오디오가 밖으로 안 나감  
(LocalWhisper가 강조하는 것과 같은 구조)

---

## 6. 한줄 정리

| 궁금한 것              | 답 |
|------------------------|----|
| 데이터 어디서?         | 샘플 wav (노트북이 자동 준비) |
| 학습 다시 함?          | 이번엔 X · 프리트레인 추론 |
| 예측이 뭐야?           | `transcribe` → 텍스트 |
| 뭘 비교해?             | tiny vs base · 속도/문장 |
| 다음에 확장하려면?     | small/medium, 한국어 음성, fine-tune |

**핵심:** Whisper는 “데이터 받아서 바로 예측”이 가능한 프리트레인 ASR이다.  
먼저 **tiny로 파이프라인 검증** → 필요하면 **base로 품질 비교**.
