# 커버 한 장에서 주기적인 움직임 예측하기

[동결한 DINOv2 Small](https://huggingface.co/facebook/dinov2-small)로 이미지 패치의 특징을 추출한다. 작은 합성곱 모델이 방향과 효과별 영역을 예측하고, 원화를 어느 좌표에서 다시 읽을지 계산해 H.264 MP4를 만든다. 원화의 파일명, 제목, 작품별 프리셋이나 수동 영역 입력을 사용하지 않는다. 파동 주기, 변위 상한, 저신뢰 처리, 레이어 합성은 코드로 제어한다.

## 실행

저장소 루트에서 Python 3.11 환경을 사용한다. CUDA용 PyTorch가 이미 설치돼 있다면 해당 환경을 사용할 수 있다.

```bash
python -m pip install -r inference/cover_motion/requirements.txt
python -m inference.cover_motion cover.jpg --model my-model --out outputs/loop --save-maps
python -m inference.cover_motion a.jpg b.png --model my-model --out outputs/hq --size 640 --fps 24 --seconds 4
python -m inference.cover_motion cover.jpg --model my-model --out outputs/parallel --frame-workers 4
```

`--frame-workers`로 한 영상에서 동시에 계산할 프레임 수를 1~4로 지정할 수 있다. 기본은 1이다. 여러 프레임을 함께 계산해도 원화와 제어 지도는 공유하고 인코더에는 시간순으로 보낸다. 대기열의 크기를 스레드 수로 제한한다. 병렬 실행은 추가 메모리와 CPU를 사용하므로 동시에 여러 커버를 처리하는 환경에서는 별도로 측정한다.

모델 디렉터리의 파일은 다음과 같다. 개인 연구 자료 및 그 자료로 학습한 가중치는 Git에 포함하지 않는다.

| 경로 | 역할 |
|---|---|
| `head.safetensors` | 필수. 아래 학습 절차로 저장한 움직임 헤드 |
| `encoder/` | 로컬 DINOv2 Small의 config와 safetensors. 없으면 고정한 Hugging Face 리비전을 요청한다. `--encoder`로 다른 로컬 위치 지정 가능 |
| `material.safetensors` | 선택. 재질별 특징을 이용해 활동 영역을 보완하는 작은 MLP |
| `ppocr.onnx` | 선택. [OpenCV PP-OCRv3](https://huggingface.co/opencv/text_detection_ppocr/tree/c299e81aedeaf5d4f741fccccea491fb32db005f)의 `text_detection_en_ppocrv3_2023may.onnx`. 검출한 글자 주변을 보호한다. |

`--strength`의 범위는 0~2이고 기본은 1이다. 0이면 움직임을 적용하지 않는다. `--motion-only`로 재질 모델을 제외하고 `--no-layers`로 전경 분리를 생략할 수 있다. 여러 장을 함께 처리할 때는 파일 이름이 겹치지 않아야 한다. 출력할 폴더의 같은 이름 MP4는 인코딩 성공 후 교체된다. `--save-maps`는 예측, 후처리된 흐름, 흔들림, 물결, 글자 보호 영역을 NumPy 아카이브에도 저장한다. 기록하는 `total_s`에는 추가 지도 저장, 모델 로드, 파이썬 시작 비용이 빠져 있다.

1. [inputs.py](inputs.py)에서 이미지 비율에 가까운 패치 격자를 정하고 [encoder.py](encoder.py)에서 마지막 층과 선택적으로 8번째 층의 특징을 추출한다.
2. [head.py](head.py)의 출력은 흐름 벡터 2개 성분, 흔들림 축 2개 성분, 다섯 효과의 활성 로짓이다. 한 패치에 여러 효과가 겹칠 수 있다.
3. [planner.py](planner.py)는 예측을 결합하고 글자를 보호한다. 천과 머리카락에 국소적인 반응이 있으면 GrabCut으로 전경을 분리한다. 신뢰도가 낮을 때는 기존 밝은 부분의 빛만 변화시킨다.
4. [render.py](render.py)는 시간 `i/N`을 사용한다. 마지막에 첫 프레임을 덧붙이지 않는다. 프레임은 메모리에 전부 쌓지 않고 인코더에 순서대로 전달한다.

## PyTorch 없이 CPU에서 실행

PyTorch로 학습한 모델을 한 번 내보내 두면, 실행 환경에는 ONNX Runtime과 영상 처리 라이브러리만 필요하다. 원본 모델과 변환본은 서로 다른 디렉터리에 보관한다.

학습 환경에서 실행하는 변환 예시다. `my-model/encoder/`에 로컬 DINOv2 Small 체크포인트가 있어야 한다.

```bash
python -m pip install onnx==1.23.2 onnxruntime==1.32.0
python -m inference.cover_motion.export my-model outputs/lite --bits 8
python -m inference.cover_motion.export my-model outputs/reference --bits 32
```

아래는 별도의 추론 환경에서 실행한다. `motion.onnx`에는 인코더, 움직임 헤드, 원본에 있었던 경우 재질 헤드까지 들어 있다. `ppocr.onnx`는 글자 보호를 위한 별도 파일로 함께 복사된다. 출력 경로의 기존 MP4는 인코딩 성공 후 교체된다.

```bash
python -m pip install -r inference/cover_motion/requirements-lite.txt
python -m inference.cover_motion cover.jpg --model outputs/lite --out outputs/loops --device cpu
```

`--bits 8`은 ONNX Runtime의 MatMulNBits 연산으로 상수 행렬 가중치를 대칭 8비트, 블록 64개 단위로 압축한다. 활성값과 합성곱에는 부동소수점 연산을 쓴다. 크기 절감과 실행 속도는 별도로 비교한다. `--bits 32`를 기준으로 두면 런타임을 바꾼 영향과 압축 효과를 구분할 수 있다. 두 경우 모두 `--device cuda`와 `--encoder`는 사용할 수 없다. `--motion-only`, `--no-layers`, `--save-maps`는 두 실행 환경에서 같은 의미다.

## 움직임 학습

직접 제작했거나 학습이 허용된 원화와 지도를 준비한다. 아래 예시는 `data/corpus/`에 입력 자료를 두고 `outputs/` 아래에 결과를 남긴다.

- `index.json`은 `[{"id":"art01","group":"creator01"}, ...]` 형태의 작품 목록이다. 같은 창작자나 변형본을 같은 group으로 묶는다. 선택 필드 `phash`는 16진수 지각 해시다.
- `art01.png`는 배경까지 포함한 원화다. `art01.npz`의 `maps`는 같은 구도와 비율의 H×W×7 실수 배열이다. 세로와 가로의 크기는 원화와 비례하면 된다.
- 0~1번 채널은 흐름의 x, y, 2~3번은 흔들림의 x, y다. 화면 오른쪽과 아래가 양수이고 0은 중립이다. 원본 폭과 높이에 상대적인 방향 지도를 사용한다. 정수 RGB 원본이나 프레임당 픽셀 속도를 그대로 넣지 않는다.
- 4~6번은 진행파, 나뭇잎 흔들림, 표면 물결의 강도를 0~1로 저장한다. 대상 효과가 없으면 그 채널은 0이다. 레이어를 합성할 때는 원화와 감독 지도의 변환·가림 순서를 맞춘다.

```bash
python -m inference.cover_motion.prepare data/corpus outputs/cache
python -m inference.cover_motion.split outputs/cache outputs/split.json
python -m inference.cover_motion.train cv outputs/cache outputs/split.json outputs/cv --channels 768 --smoothness 0.2
python -m inference.cover_motion.train fit outputs/cache outputs/split.json my-model --channels 768 --smoothness 0.2
python -m inference.cover_motion.train test outputs/cache outputs/split.json outputs/test --checkpoint my-model/head.safetensors
```

`split`은 작성자와 유사 작품을 묶은 뒤 개발 5분할과 약 20% 보류 그룹을 만든다. 이미 관찰한 작품의 ID를 `--development`로 지정할 수 있다. 자동 유사도 판별만으로 모든 중복을 거를 수 없으므로 목록을 검토한다. `cv`는 각 폴드에서 다시 초기화한다. `fit`은 개발 데이터를 모두 사용한다. `test`는 보류분만 불러온다.

`--architecture linear`, `point`, `spatial`과 `--views full center active`를 비교할 수 있다. 흐름 정답으로 정한 `active` 크롭은 훈련에만 사용하며 검증·추론은 전체 원화에서 수행한다. `--channels 768`은 두 층의 특징을 사용하므로 `prepare --last-only`와 함께 사용할 수 없다. 큰 격자는 준비와 훈련 모두에 `--patches 1296`을 지정한다.

## 선택적인 재질 모델

[inputs.py](inputs.py)의 `MATERIALS` 순서를 따라 `queries.json`에 속성명과 해당 키워드 배열을 저장한다. `index.json`에는 id와 group을, 작품별 `<id>.npz`에는 마지막 층 단위 벡터 `features`(384×H×W)와 동일한 격자로 평균한 `target`(13×H×W, 0~1)을 둔다. 실험에서는 [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined)의 영역 점수를 사용했다. 별도 보류 작품은 이 자료에서도 제외해야 한다. 첫 명령은 교사 점수와의 일치도를 검증하고 두 번째 명령은 같은 데이터 전부로 재학습한다.

```bash
python -m inference.cover_motion.material data/appearance outputs/appearance-check
python -m inference.cover_motion.material data/appearance my-model --all
```

## 해석할 때 주의할 점

움직임 AP는 작가가 효과를 표시한 곳이 높은 순위에 있는지를 측정한다. 물체 이름의 정확도나 영상 선호도를 나타내지 않는다. 방향은 정지 이미지 하나에서 유일하게 결정되지 않는다. 배경 미세 흔들림, 얇은 물체의 잔상, 검출하지 못한 문자와 머리카락의 가림은 별도 영상으로 확인한다. 여러 스타일의 원화와 보지 않은 그룹의 실제 재생본을 함께 비교한다.

검증 명령은 `python -m unittest discover -s inference/tests`다. 단위 테스트는 네트워크나 사전학습 모델 다운로드 없이 실행된다.
