# 커버 한 장에서 주기적인 움직임 예측하기

[동결한 DINOv2 Small](https://huggingface.co/facebook/dinov2-small)로 이미지 패치의 특징을 추출한다. 작은 합성곱 모델이 방향과 효과별 영역을 예측하고, 원화를 어느 좌표에서 다시 읽을지 계산해 H.264 MP4를 만든다. 자동 생성은 원화의 파일명, 제목, 작품별 프리셋과 수동 입력을 사용하지 않는다. 생성 후 원하는 영역을 직접 지정할 수 있다. 파동 주기, 변위 상한, 저신뢰 처리, 레이어 합성은 코드로 제어한다.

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

## Studio 연출과 모델 확인

같은 입력 그림을 서로 다른 모델 구성으로 비교할 수 있다. 아래 예시는 Studio용 가중치가 있는 로컬 디렉터리를 사용한다. 저장소에는 연구용 체크포인트와 학습 미리보기가 들어 있지 않다. 아래의 기존 제어 모델 학습만 실행하면 Studio 전용 예측 계층은 만들어지지 않는다.

```powershell
python -m inference.cover_motion cover.jpg --model studio-model --out outputs/studio --studio --save-maps --size 640 --seconds 6 --fps 24 --frame-workers 4
python -m inference.cover_motion cover.jpg --model studio-model --out outputs/compact --studio --compact --save-maps --size 640 --seconds 6 --fps 24 --frame-workers 4
```

`--studio`는 재질 모델과 레이어를 사용하므로 `--motion-only`, `--no-layers`와 함께 쓸 수 없다. 기존 제어 모델과 재질 모델만 있어도 같은 합성기를 실행할 수 있다. 이 경우 시간 변화 예측과 추가 장면 정보가 빠진다. Studio를 끈 상태에서 원래의 제어 모델 동작도 비교할 수 있다.

| 추가 파일 | 입력과 역할 |
|---|---|
| `activity.safetensors` | 약 576패치의 DINOv2 특징과 명암 구조에서 광류 크기, 색 변화의 순위, 왕복 운동축 두 성분을 구한다. |
| `surface.safetensors` | 국소 특징과 이미지 평균에서 29개 재질·장면 지도, 46개 전역 개념 점수를 구한다. |
| `depth.safetensors` | 깊이 디코더가 DINOv2의 3·6·9·12층 특징을 공유한다. 큰 값일수록 가까운 상대 거리다. |
| `scene.onnx` | [SigLIP 2](https://huggingface.co/google/siglip2-base-patch16-384)의 시각 부분과 미리 계산한 고정 문구의 투영값으로 전역 점수를 대체한다. |

CPU용 내보내기에서는 앞의 세 예측 계층도 `motion.onnx`에 포함한다. `--compact` 또는 `scene.onnx`가 없는 경우 외형 학생의 전역 출력을 사용하며 작은 격자에서 계산을 공유한다. 정밀 경로의 외형·거리 지도는 약 1,296패치를 사용한다. PyTorch 경로에서도 선택한 `scene.onnx`가 있다면 ONNX Runtime이 필요하다. `requirements-lite.txt`는 CPU 내보내기 결과를 실행하는 용도다.

**무엇을 학습했나**

- [미리보기 처리](preview.py)는 첫 장과 뒤 프레임의 연속 광류 및 RGB 차이로 학습 표적을 만든다. 추론 시 입력은 첫 장뿐이다. 각 패치의 순위는 한 그림 안에서 비교한다. [운동 예측](activity.py)에는 축을 180도 돌려도 값이 같은 cos(2θ), sin(2θ)를 사용한다. 왕복하는 머리카락의 방향이 상쇄되는 문제를 줄인다.
- [외형 학생](surface.py)은 위치별 교사 점수와 전역 점수를 함께 예측한다. [거리 디코더](depth.py)는 [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf)의 투영을 기존 인코더의 특징에 맞춰 조정한 뒤 학습했다. 이 지도는 깊이 교사와의 일치도를 측정할 수 있지만 실측 거리의 정답을 제공하지 않는다.
- [장면 선택](studio/director.py)은 예측 지도와 실제 외곽선을 확인한다. 합성기는 원화에서 레이어를 나누고 주기적인 변형, 빛, 흐름, 입자 운동을 계산한다. 시간과 궤적에는 설계한 규칙이 포함된다. 곡명이나 정답 좌표는 입력에 쓰지 않는다.

`--save-maps`에서 `prediction`은 기존 제어 출력, `activity`는 원시 시간 변화 예측, `motion_rank`와 `color_rank`는 보간·변환한 상대 순위다. `depth`는 상대 거리, `applied`는 합성 가중치, `guard`는 원화 복원 비율이다. `material_*`, `score_*`는 추가 모델이 있을 때 기록한다. 선택한 물체의 운동 크기와 실제로 변한 픽셀은 결과 영상에서 함께 확인한다.

훈련과 검증의 작성자 및 유사 이미지를 분리했다. 새 작성자의 GIF 151개에서 첫 장만 넣고 광류 상위 25% 패치를 찾는 평균 AP는 기존 제어 로짓 0.3359, 새 순위 출력 0.4713이었다. 방향성이 확인된 150개에서 두 크기의 경계 접선을 조합한 기준은 평균 27.33°, 새 예측은 23.91°였다. 이는 프레임에서 측정한 변화와의 일치도다. 어떤 표지에 어떤 효과를 넣어야 좋을지나 시청자의 선호는 별도로 검증해야 한다.

## Cinema에서 물체의 경계를 사용하기

Cinema는 이미지 한 장에서 움직일 후보를 찾고 배경과 전경을 별도로 처리한다. 4B 모델은 후보를 고를 때만 쓴다. 프레임마다 원본의 좌표·조명·입자를 주기 함수로 다시 계산한다. 표지별로 준비한 각본이나 파일 이름은 선택에 관여하지 않는다.

Python 3.11과 CUDA용 PyTorch가 필요하다. **모델 파일은 로컬에서 별도 준비**한다. 저장소에서 실행할 때는 다음 명령을 사용한다.

```powershell
python -m pip install -r inference/cover_motion/requirements-cinema.txt
python -m inference.cover_motion cover.jpg --model studio-model --cinema vision-models --out outputs/cinema --size 640 --seconds 6 --fps 24 --frame-workers 4 --save-maps
```

| 위치 | 용도 |
|---|---|
| `studio-model/` | 위의 Studio 모델이다. 기존 ONNX 또는 PyTorch 내보내기 중 하나를 사용한다. 재질 지도는 필수다. |
| `vision-models/Qwen3-VL-4B-Instruct/` | [모델과 프로세서](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)를 함께 둔다. 오프라인에서 후보의 종류·위치와 동작을 제안한다. |
| `vision-models/sam2.1-hiera-small/` | [SAM 2.1 Small](https://huggingface.co/facebook/sam2.1-hiera-small)의 모델과 프로세서다. 한 번 계산한 특징으로 여러 사각형을 분할한다. |
| `vision-models/big-lama.pt` | 선택 사항이다. 전경 뒤에 가려진 면을 복원한다. [체크섬](cinema/matting.py)이 일치하는 로컬 파일만 열며 생략하면 주변의 보이는 픽셀을 연장한다. |
| `studio-model/response.safetensors` | 선택 사항이다. 활동 헤드와 같은 특징에서 움직임과 색 변화 순위, 한 방향으로 이동하는 경향, 위치 변화의 상대 비중을 추정한다. ONNX에서는 같은 그래프의 `response` 출력으로 저장한다. |

- `--cinema`는 Studio 동작 선택과 레이어를 사용한다. `--no-layers`, `--motion-only`와 함께 쓸 수 없다. `--compact`는 기존 장면 분류기의 계산 범위만 바꾼다.
- ONNX 본체는 CPU에서 실행한다. Cinema의 시각 모델은 첫 번째 CUDA 장치를 사용하고 준비된 인스턴스를 배치의 모든 입력에서 재사용한다. 결과의 `device`와 `cinema.device`는 각각 이 두 경로를 가리킨다. `peak_mib`는 PyTorch의 최대 할당량이며 장치 전체 메모리 소비는 더 클 수 있다.
- 기본 가중치 정밀도는 BF16이다. 선택적으로 `python -m pip install bitsandbytes==0.51.0`을 실행한 뒤 `--low-memory`를 지정하면 언어 모델 일부에 NF4 양자화를 적용한다. 제안하는 물체와 동작이 달라질 수 있다. GPU가 없는 환경에서는 `--studio` 또는 아래의 `--student`를 사용한다.
- 물체 제안은 정규화 좌표·허용된 동작·문자열 길이·개수를 확인한다. 상자에 잘 맞는 분할 후보를 고르고 불안정한 결과는 버린다. 전체 동작을 두 번 물어 선택지를 뒤집어도 선택이 유지되는지 본다. 답이 같아도 형태와 소재를 별도로 확인한다. `studio.regions`와 `studio.advice`는 후보이고 실제 선택은 `subject`다.
- `--save-maps`의 `regions`는 고정할 대상을 포함한 분할 후보의 합집합이다. `persistence`는 방향 지속성, `relative_motion`은 위치 변화의 상대 비중이다. 두 값은 실제 이동 픽셀 수나 방향의 부호를 나타내지 않는다. `applied`와 `guard`로 실제 합성 가중치와 보호 범위를 구분할 수 있다.
- `CoverAnimator.animate(..., progress=callback)`은 해당 단계가 시작될 때 `predict`, `locate`, `segment`, `compose`, `render` 중 실행하는 단계의 이름을 전달한다. 처리 시간은 같은 프로세스에서 모델 준비, 예측, 장면 결정, 인코딩을 구분해 측정한다. 분석 지도 저장은 `total_s`에서 제외한다.

**알아둘 한계**　정지 이미지 한 장으로 원작자의 연출 의도를 확정할 수 없다. 배경 복원은 관측하지 못한 픽셀의 추정이다. 잘린 물체, 여러 겹의 작은 활자, 추상화는 동작이 약하거나 잘못된 효과가 선택될 수 있다. 사용 전에는 각 모델과 원화의 사용 조건을 확인한다.

## CPU에서 물체 위치와 동작을 함께 예측하기

`--student`는 같은 이미지 인코더에서 장면의 동작 후보, 물체별 영역과 세부 부위의 점수를 읽는다. 매 프레임 신경망을 호출하지 않는다. 정밀판의 외부 시각·언어 모델이나 SAM 2, CUDA 없이도 실행할 수 있다. 학습한 가중치는 포함하지 않는다.

```powershell
python -m pip install -r inference/cover_motion/requirements-lite.txt
python -m inference.cover_motion my-cover.jpg --model student-onnx --student --out outputs/student --size 640 --seconds 6 --fps 24 --frame-workers 4 --save-maps
```

- 학습 환경에서는 기존 Studio 체크포인트에 아래 헤드를 추가하고 `python -m inference.cover_motion.export student-torch student-onnx --bits 8`로 내보낸다. ONNX의 출력 채널 이름과 순서는 모델 메타데이터에 기록된다. 원본 인코더와 채널 순서가 다른 체크포인트는 사용할 수 없다.
- [choice.safetensors](cinema/choice.py)는 필수다. 패치 평균을 정규화해 14개 후보 점수를 구한다. 같은 원화를 두 순서로 물은 교사의 분포를 평균하고, 1순위가 안정적이지 않은 예시는 교차 엔트로피의 가중치를 줄인다. 학생의 최댓값이 0.75 미만이면 전역 추천을 보류한다.
- [actors.safetensors](cinema/actor.py)는 위치 추정에 사용한다. 서로 겹칠 수 있는 16개 부위와 5개 동작 종류를 패치별로 학습한다. 일부 영역만 교사가 선택하므로 표시되지 않은 종류의 손실을 낮춘다. 실제 영상에서 측정한 움직임의 크기와 선택 가능성을 따로 처리한다.
- `details.safetensors`는 부위별 특징 평균과 공통의 공분산으로 학습한 15개 선형 분류기다. 예를 들어 동물과 날개의 특징이 같은 곳에 있는지, 한 동물의 가는 끝이 배경과 분리되는지 확인한다. 드문 물체는 비슷한 재질이나 형태와 혼동할 수 있다. 이 헤드는 `actors.safetensors`를 함께 사용한다.
- `--save-maps`에 `choices`, `actor_*`, `part_*`가 추가된다. `choices`는 추천 분포이고 `actor_*`는 독립적인 영역 점수다. `part_*`는 음수도 가능한 표준화된 반응이다. [합성기에 넘긴 후보](cinema/student.py)의 점수는 SAM의 추정 IoU와 비교할 수 없다. 문자·접촉·경계 조건으로 최종 연출이 달라진다. `--student`와 `--cinema`는 동시에 선택할 수 없다.

## 점으로 영역과 동작을 학습하기

완성된 Student에 선택적으로 추가할 수 있다. `python -m pip install "scipy>=1.11,<2"`를 학습 환경에서 한 번 실행한다. 배포용 실행기에는 SciPy가 필요 없다.

[학습 명령](../train_points.py)은 한 줄에 한 그림을 담은 UTF-8 JSONL을 받는다. 아래는 두 행의 형식 예시다. 실제 훈련 묶음에는 아홉 가지 종류가 모두 있어야 한다.

```jsonl
{"image":"covers/river.jpg","split":"train","points":{"water":[[32,75],[70,81]],"air":[[55,10]],"hold":[[20,48],[78,22]]}}
{"image":"covers/tree.jpg","split":"validation","points":{"wind":[[33,18],[68,32]],"hold":[[55,73]]}}
```

- `image`는 JSONL을 기준으로 한 로컬 경로다. `points`의 각 점은 방향을 보정한 원본의 왼쪽 위를 기준으로 가로와 세로에 대한 백분율 `[x, y]`로 표시한다. 각 좌표는 0 이상 100 미만이다. 사진마다 움직일 점과 고정할 점이 모두 필요하다. 표시하지 않은 패치는 정답에서 제외한다.
- [채널 순서](cinema/roles.py)는 `water` 물결, `air` 구름·안개, `wind` 식물, `body` 생물·천, `flow` 안료, `light` 발광, `orbit` 회전광, `print` 인쇄면 조명, `hold` 고정이다.
- 같은 그림의 크롭, 변형과 동일한 작가의 작품이 서로 다른 분할에 들어가지 않도록 먼저 묶는다. 명령은 RGB로 읽은 뒤 완전히 일치하는 중복을 검사한다. 비슷한 그림이나 제작자가 같은 그림은 별도로 확인해야 한다.

```bash
python -m inference.train_points points.jsonl check-points --encoder student-torch/encoder
python -m inference.train_points points.jsonl student-torch --encoder student-torch/encoder --refit
python -m inference.cover_motion.export student-torch student-onnx --bits 8
```

첫 명령은 훈련 자료만 사용한다. `within_image_ranking`은 같은 표지 안에서 움직이는 점의 점수가 고정할 점보다 높은 비율을 그림별로 구해 평균한 값이다. 동점은 절반으로 계산한다. 두 번째 명령은 검증까지 합쳐 다시 학습하므로 이후에는 새로운 그림으로 평가한다. 기존 `points-v1.npy`를 덮어쓰지 않는다.

동결한 인코더가 마지막 층과 8번째 층에서 뽑은 768개 국소 특징과 같은 그림의 평균 768개, 절편 하나를 사용한다. 가중치는 [1537, 9] 크기의 FP32 행렬이다. 클래스 빈도의 제곱근에 반비례하는 가중치를 곱한 다중 클래스 교차 엔트로피와 절편을 제외한 L2 페널티를 최소화한다. 내보낼 때 `motion.onnx`에 포함된다. `--save-maps`를 쓰면 9개 지도 `points`를 볼 수 있다. 확률이 높아도 재질, 선, 접점과 보존 영역 때문에 다른 동작을 고를 수 있다. 이전 ONNX에도 기존 경로를 유지한다.

별도 실험용 `intent-v1.npy`는 전체 그림의 동작 종류를 바꾸는 선택 구성이다. 세부 부위가 있는 Student와 `scene.onnx`가 필요하다. 위치 학습이나 아래 편집에 필요한 파일은 아니다.

## 자동 생성 뒤에 원하는 범위를 지정하기

한 장씩 `--student --guide`로 편집할 수 있다. 다음은 화면 왼쪽에서 오른쪽으로 바람을 주고 중앙을 고정하는 예다. 셸에서 따옴표가 변형되는 경우 Python의 `subprocess.run`을 사용해 JSON 문자열을 단일 인수로 전달한다.

```bash
python -m inference.cover_motion cover.jpg --model student-onnx --student --out outputs/edit --guide '{"action":"wind","amount":100,"angle":0,"strokes":[["move",160,[[200,300],[800,300]]],["hold",65,[[500,300]]]]}'
```

- `action`에는 `auto`, `float`, `wind`, `water`, `flow`, `body`, `air`, `light`, `orbit`, `spin`을 쓴다. `auto`에서는 고정만 가능하다. `float`에서는 칠한 부분을 단서로 물체 경계를 찾아 분리한다. 분리가 어려우면 칠한 범위에서 변형한다. `spin`은 원판 안의 그림 자체를 돌린다. 나머지 효과에서 `move`만 사용하면 칠한 곳에서만 동작한다.
- `amount`는 25~175의 정수 백분율이며 `--strength` 대신 쓴다. `angle`은 오른쪽에서 시계 방향으로 잰 각도 0~359도다. 자동, 물체 이동, 물결, 회전광은 방향을 따로 쓰지 않는다.
- `strokes`의 각 항목은 `[종류, 반경, 좌표 목록]`이다. 편집 좌표는 학습 표기와 단위가 다르다. x와 y는 각 변을 0~1000으로 나눈 정수다. 반경은 짧은 변의 1000분율로 5~350이다. 고정 `hold`가 이동 `move`보다 우선한다. 선 32개, 점 384개, ASCII 6,144자 이내로 제한한다.

- `spin`에서 원판별로 `["move",반경,[[중심x,중심y]]]`를 추가한다. 반경은 최대 500이다. `angle`이 180 이상이면 반시계 방향이다. `amount`가 50이면 15도 왕복, 100이면 한 바퀴, 150이면 두 바퀴를 돈다. 원판끼리 겹치지 않게 그린다.

### 한 점에서 움직일 범위 넓히기

점 출력과 부위 지도가 있는 Student에서 같은 디렉터리에 다음 파일을 추가할 수 있다. 기존 자동 모델과 직접 칠한 범위는 이 계수 없이도 동작한다.

| 파일 | 하는 일 |
|---|---|
| `affinity-v1.npy` | 누른 패치와 같은 동작을 받을 다른 패치의 점수를 구한다. |
| `anchor-v1.npy` | 선택한 효과를 적용할 첫 좌표를 제안한다. 없으면 글자를 피하며 주변 점수가 높은 곳을 쓴다. |
| `proposal-v1.npy` | 위치 점수와 장면 개념을 종합해 일부 자동 연출을 바꾼다. 위 두 파일과 `scene.onnx`가 필요하다. |

점 하나마다 `["pick",15,[[x,y]]]` 형태의 획을 사용한다. 반경을 15로 통일하고 최대 8개까지 허용한다. `wind`, `air`, `water`, `flow`, `body`, `light`, `orbit`에서만 사용한다. 이때 영역 전체를 칠하지 않아도 된다. 같은 동작이 필요한 부분을 추정해 넓히고 `move`로 더하거나 `hold`로 고정할 수 있다. 다른 물체까지 붙을 수 있으므로 편집기의 범위를 확인한다. 이 범위는 최종 픽셀의 정확한 변위와 다를 수 있다.

```bash
python -m inference.cover_motion cover.jpg --model student-onnx --student --out outputs/edit --guide '{"action":"body","amount":100,"angle":90,"strokes":[["pick",15,[[480,320]]],["hold",80,[[230,510]]]]}'
```

### 추천과 선택 학습

위치층을 학습하는 JSONL의 각 표지에 `selection`을 추가한다. `--student --save-selection`으로 생성한 `.edit.npz` 파일까지의 경로다. 실행하는 이미지와 표지의 방향, 비율, 내용이 같아야 한다. 점은 앞서 설명한 백분율, 학습 자료의 분할은 `train` 또는 `validation`이다. 훈련 표지와 같은 작품 또는 같은 작가로 학습한 위치층으로 해당 표지의 점수를 만들면 검증에 유리하게 영향을 줄 수 있다. 훈련 표지를 작가별로 분리하고 한 묶음을 제외한 나머지에 학습한 모델로 그 묶음의 입력을 생성한다. 별도 검증 자료는 학습에 포함하지 않는다.

```json
{"image":"images/art01.png","selection":"maps/art01.edit.npz","split":"train","points":{"wind":[[31,42],[27,56]],"hold":[[60,10]]}}
```

```bash
python -m inference.cover_motion images/art01.png --student --model weights/fold-1 --out maps --save-selection --size 640
python -m inference.train_selection points.jsonl outputs/selection
python -m inference.train_selection points.jsonl outputs/selection --proposal
```

첫 학습은 위치 제안과 한 점의 확장, 다음 학습은 자동 동작 분류에 쓰는 가중치를 만든다. 확장 모델에는 같은 동작의 서로 다른 패치 둘 이상과 고정점이 있는 표지가 필요하다. 자동 분류는 서로 다른 장면과 움직임이 필요하며 `scene.onnx`를 활성화한 채 저장한 지도를 쓴다. 같은 이름의 기존 모델은 덮어쓰지 않는다. 학습 후 필요한 계수만 Student 디렉터리에 복사한다. 원화와 위치 정보가 담긴 학습 자료, `.edit.npz` 자체는 공개 폴더에 두지 않는다.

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

## 결과 파일과 진행 상태

기본 출력은 프레임별 양자화 값을 고정한 분석용 MP4다. `--web`을 주면 같은 장면을 H.264 CRF 15로 저장한다. 6프레임 이상이면 첫 두 장과 마지막 두 장의 양자화 값을 낮춘다. 원본과 보관본을 함께 유지할 때는 서로 다른 출력 경로를 쓴다. 화면비를 유지하며 가로세로를 짝수로 맞춘다.

`CoverAnimator.animate(..., web=True, frame_progress=callback)`을 쓰면 프레임을 인코더에 전달할 때마다 `callback(done, total)`이 호출 스레드에서 실행된다. 파일을 열어 프레임 수와 첫 프레임을 확인하고 출력 경로에 교체한 뒤 함수가 반환된다. 마지막 콜백 시점에는 저장이 완료되지 않았을 수 있다. 콜백에서 작업 중단 예외를 던지면 인코더를 닫고 임시 파일을 정리한다.

영역 합성은 가까운 물체를 넘어서 배경을 읽지 않도록 구름의 이동 거리를 제한한다. 날개가 몸통과 넓게 맞닿은 경우에는 외곽선을 보존하고 내부에서 변형한다. 물결과 잎이 있는 그림에서는 가는 흰 글자의 대비를 올려 재검출한다. 보호 영역이 넓으면 변화가 약해질 수 있다.

## 해석할 때 주의할 점

움직임 AP는 작가가 효과를 표시한 곳이 높은 순위에 있는지를 측정한다. 물체 이름의 정확도나 영상 선호도를 나타내지 않는다. 방향은 정지 이미지 하나에서 유일하게 결정되지 않는다. 배경 미세 흔들림, 얇은 물체의 잔상, 검출하지 못한 문자와 머리카락의 가림은 별도 영상으로 확인한다. 여러 스타일의 원화와 보지 않은 그룹의 실제 재생본을 함께 비교한다.

검증 명령은 `python -m unittest discover -s inference/tests`다. 단위 테스트는 네트워크나 사전학습 모델 다운로드 없이 실행된다.
