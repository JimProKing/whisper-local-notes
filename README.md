# 로컬 Whisper, tiny와 base

음성 파일을 받아서 프리트레인 Whisper로 텍스트를 뽑고, tiny와 base를 비교한 기록이다. fine-tune은 하지 않았다.

2026-11-07에 노트북을 출력해서 줄마다 이유를 적고, 그 종이를 스캔해 블로그에 올렸다. 코드는 [AI_Models_LocalWhisper.py](AI_Models_LocalWhisper.py)와 [AI_Models_LocalWhisper.ipynb](AI_Models_LocalWhisper.ipynb)다. 노트북에는 실행 결과가 저장되어 있지 않아서, 2026-11-10에 이 PC의 CPU로 다시 돌린 문장과 시간을 따로 적었다.

작성: Youngchan Lee · [일기맨](https://blog.naver.com/caramel2516) · 블로그 글 [Whisper 구현해보기](https://blog.naver.com/caramel2516/224468247245)

같이 보면 좋은 기록: [AI 기본기](https://github.com/JimProKing/ai-basics-notes) · [MNIST](https://github.com/JimProKing/mnist-keras-notes)

## 파이프라인

![샘플, 모델, 전사, 비교](figures/01-pipeline.png)

1. `data/audio/jfk.flac`를 둔다. OpenAI Whisper 저장소의 짧은 영어 테스트 음성이고, 이미 있으면 다시 받지 않는다.
2. `tiny`와 `base`를 올린다. GPU가 있으면 cuda, 없으면 cpu.
3. `transcribe(..., fp16=False)`. CPU에서 반정밀도 오류를 피하려고 껐다.
4. 걸린 시간, 문장, 글자 수, 감지된 언어를 나란히 본다.

실습 메모에 적어 둔 대략적인 크기: tiny 약 75MB, base 약 150MB, small 약 500MB, medium 약 1.5GB. 이번 실습에서 실제로 돌린 것은 tiny와 base뿐이다.

## 줄 옆에 적어 둔 이유

![코드를 읽으며 적은 조건들](figures/02-line-notes.png)

- `mkdir(parents=True, exist_ok=True)` — 폴더가 있어도 에러가 나지 않게
- 파일이 있으면 다시 받지 않는다
- `smoke_tone.wav`는 모노, 샘플당 2바이트, 16,000Hz, 1초, 440Hz, 진폭 1,000. 로딩이 되는지 보는 용도다. 비교의 기준 음성은 jfk다
- `assert`는 파일이 없을 때 바로 멈추려고 넣었다
- `perf_counter`로 로드 시간과 전사 시간을 따로 잰다
- 언어는 지정하지 않는다. 한국어 녹음이면 감지 결과가 `ko`여야 한다고 적어 두었다

공책의 예상은 "짧은 영어는 둘이 비슷한 경우가 많고, tiny가 보통 더 빠르며, 고유명사·잡음·한국어는 base가 유리한 편"이다. 예상과 이번 측정이 어긋난 곳은 아래에 그대로 두었다.

## 2026-11-10, 이 PC CPU

모델은 이미 받아 둔 상태라 로드는 tiny 0.6초, base 0.8초였다. 처음 받는 시간과는 다르다. `fp16=False`.

같은 `jfk.flac` (11초):

| 모델 | 초 | 언어 | 텍스트 |
| --- | --- | --- | --- |
| tiny | 2.33 | en | And so my fellow Americans ask not what your country can do for you ask what you can do for your country. |
| base | 1.48 | en | And so my fellow Americans ask not what your country can do for you, ask what you can do for your country. |

이번 11초 클립에서는 base가 tiny보다 빨랐다. 공책에 적어 둔 "tiny가 보통 더 빠르다"는 이번 측정과는 다르다. 문장은 쉼표 하나 차이다. base가 쉼표를 남겼다. 로그 원문은 [results/2026-11-10-cpu.txt](results/2026-11-10-cpu.txt)다.

## 한국어 회의

3·4번은 영어 비교다. 5번은 다른 칸이다. 한국어로 녹음된 파일 하나를 base로 전사한다. 고르는 순서는 `meeting_sample.mp3`, `my.wav`, `my.mp3`, `my.m4a`, `my.flac`다.

![있는 파일과 없는 파일](figures/03-meeting-files.png)

이 폴더에는 `meeting_sample.mp3`가 없고 `my.mp3`가 있다. 길이 59.9초라, 노트북에 적어 둔 "약 60초"와 맞다. 코드는 있는 파일 중 첫 번째를 고르므로 이 녹음을 탄다. 정답 대본은 [data/audio/meeting_sample.txt](data/audio/meeting_sample.txt)다.

base, 6.03초, 감지 언어 `ko`:

> 안녕하세요? 3월 12일 주간 회의를 시작하겠습니다. 오늘 안 꺼는 3가지입니다. 모델 배포 1. 버그 수정 다음 스프린트 범위입니다. 대폰은 금요일 오후 4시로 잡았습니다. 휘스터베이스 모델을 기본값으로 두고 타인이는 저사양 기기용 옥션으로 남기겠습니다. 버그는 두 건입니다. 첫번째는 긴 녹음에서 앞부분이 잘리는 문제고 두 번째는 한국어 고유명사 인식률이 낮은 문제입니다. 이번 주에 재현 로그를 공유하겠습니다. 다음 스프린트는 회의록 자동 요약이랑 화자 구분 실험까지 넣추어. 액션 아이템은 김민수가 배포 체크리스트 박서연이 버그특해 정리입니다. 이상입니다.

대본과 나란히 보면, 적어 둔 대로 화자 표지(사회자, 서연, 민수)는 빠지고 말한 내용만 이어진다. 문장 안에 있던 이름은 남았다. 김민수, 박서연.

| 대본 | base가 들은 것 |
| --- | --- |
| 안건 | 안 꺼 |
| 배포 일정 | 배포 1 |
| 배포는 | 대폰은 |
| 네 시 | 4시 |
| Whisper base | 휘스터베이스 |
| tiny는 | 타인이는 |
| 옵션 | 옥션 |
| 넣죠 | 넣추어 |
| 버그 티켓 | 버그특해 |

버그가 두 건이라는 내용, 긴 녹음에서 앞이 잘린다는 문장, 한국어 고유명사 인식률, 재현 로그, 회의록 자동 요약, 화자 구분까지는 알아들었다. 고유명사와 짧은 영어 단어에서 무너진다는 공책의 예상이 이 녹음에서 그대로 보인다. 숫자를 더 좋게 만들려고 `language="ko"`로 다시 맞추지는 않았다. 그건 노트에 다음 단계로 적어 둔 일이다.

## 실행

FFmpeg가 PATH에 있어야 한다. Windows에서는 `winget install Gyan.FFmpeg`로 설치했다.

```text
pip install -r requirements.txt
python AI_Models_LocalWhisper.py
```

스크립트는 jfk가 없으면 받고, tiny와 base로 전사한 뒤, `my.mp3` 같은 파일이 있으면 base로 한 번 더 전사한다.

## 출력본에 펜으로 덧붙인 노트

환경, 패키지, jfk를 받는 이유, 16,000Hz와 440Hz.

![1쪽](notes/2026-11-07-01-setup.jpg)

모델 로드, cuda와 cpu, assert, 전사 루프.

![2쪽](notes/2026-11-07-02-load-and-transcribe.jpg)

속도 막대그래프를 그리는 칸, 회의록 셀이 하는 일.

![3쪽](notes/2026-11-07-03-compare-and-meeting.jpg)

회의 파일을 고르는 코드와, 다음에 해볼 일. small 추가, `language="ko"`, Hugging Face로 fine-tune 입문.

![4쪽](notes/2026-11-07-04-closing.jpg)

정리 메모는 [AI_Models_LocalWhisper.md](AI_Models_LocalWhisper.md)에도 있다.
