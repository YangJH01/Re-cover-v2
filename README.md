<div align="center">

# Live2D Album Art

<img src="./assets/banner.jpg" alt="Live2D Album Art Banner" width="900" />

### 음악 검색 결과의 앨범아트를 Live2D 스타일 루프 영상(MP4)으로 자동 생성하는 서비스

<br/>

<!-- ✅ Links -->
<p>
  <a href="https://www.youtube.com/watch?v=Uy5Pq1Zzlok" target="_blank"><b>발표영상</b></a>
  &nbsp;•&nbsp;
  <a href="./assets/CV-04 발표.pdf" target="_blank"><b>발표자료</b></a>
  &nbsp;•&nbsp;
  <a href="./assets/CV04 Final project WrapUp report.pdf" target="_blank"><b>랩업 리포트</b></a>
</p>


<br/>

<!-- ✅ Tech Stack Badges -->
<img src="https://img.shields.io/badge/React-61DAFB?style=flat&logo=react&logoColor=black" />
<img src="https://img.shields.io/badge/TypeScript-3178C6?style=flat&logo=typescript&logoColor=white" />
<img src="https://img.shields.io/badge/Vite-646CFF?style=flat&logo=vite&logoColor=white" />
<img src="https://img.shields.io/badge/Tailwind_CSS-06B6D4?style=flat&logo=tailwindcss&logoColor=white" />
<img src="https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white" />
<img src="https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white" />
<img src="https://img.shields.io/badge/ComfyUI-111111?style=flat&logo=github&logoColor=white" />
<img src="https://img.shields.io/badge/FFmpeg-007808?style=flat&logo=ffmpeg&logoColor=white" />

</div>


---

## 목차
- [프로젝트 소개](#프로젝트-소개)
- [결과물](#결과물)
- [주요 기능](#주요-기능)
- [핵심 문제와 해결](#핵심-문제와-해결)
- [시스템 아키텍처](#시스템-아키텍처)
- [생성 파이프라인](#생성-파이프라인)
- [ComfyUI 설정 가이드](#comfyui-설정-가이드)
- [API 개요](#api-개요)
- [Links](#links)
- [팀원 소개](#팀원-소개)
- [Future Work](#future-work)

---

## CPU로 새 표지 만들기

별도 모델 디렉터리가 있으면 CPU 모드를 사용할 수 있습니다. 이미지 한 장에서 움직일 위치와 부위를 추정해 비율을 유지한 6초짜리 H.264 영상으로 만듭니다. 이 경로는 ComfyUI 서버, 워크플로 파일, CUDA를 사용하지 않습니다. 기존 설정으로 실행하면 아래의 ComfyUI 방식이 유지됩니다.

### 준비

- Python 3.11과 Node.js를 사용합니다. [추론 문서](inference/cover_motion/README.md)의 Student로 내보낸 `motion.onnx`가 필요합니다. `scene.onnx`와 `ppocr.onnx`도 함께 두면 장면과 작은 글씨를 판별합니다. 학습 데이터, 표지, 실행용 가중치는 저장소에 포함하지 않습니다.
- 다음은 저장소 루트에서 시작하는 PowerShell 예입니다. 설치한 패키지와 모델만으로 내 표지와 내 음악 파일을 사용할 수 있습니다. 외부 곡 검색은 네트워크가 필요합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt -r inference/cover_motion/requirements-lite.txt
npm --prefix frontend ci
npm --prefix frontend run build
$env:COVER_MOTION_MODEL = "weights/student"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

[로컬 플레이어](http://127.0.0.1:8000/player/)에서 **내 표지 열기**를 누릅니다. JPEG, PNG 또는 WebP 정지 이미지 한 장을 받습니다. 파일 크기는 최대 12MiB, 해상도는 1,600만 화소 이하, 가로세로 비율은 1:4~4:1입니다. **내 음악 듣기**는 브라우저에서만 파일을 엽니다. 표지를 처리하는 동안에도 곡을 재생할 수 있습니다. 검색에 사용되는 앨범 이미지와 음원의 이용 범위를 확인하세요. [iTunes Search API 안내](https://performance-partners.apple.com/search-api)

**밀어서 비교**는 같은 위치에서 원본과 움직이는 화면을 나란히 보여 줍니다. **움직임 지정**을 누르면 직접 열었던 표지에서 원하는 영역과 효과를 바꿀 수 있습니다. 민트색으로 움직일 곳을 칠하고 빨간색으로 가릴 곳을 고정합니다. **원판 회전**은 중심에서 테두리까지 끌어 크기를 정합니다. 잘못 선택하면 **자동 결과로 돌아가기**를 누릅니다. 같은 탭에서 방금 열었던 파일을 기준으로 최근 6회까지 편집할 수 있습니다. 브라우저를 새로 열었을 때는 원본을 다시 선택해 주세요.

[선택 모델](inference/cover_motion/README.md#한-점에서-움직일-범위-넓히기)을 추가하면 **AI 선택**으로 한 점을 짚거나 **위치 추천**을 눌러 효과를 적용할 부분을 제안받을 수 있습니다. 같은 효과를 받을 것으로 예상한 곳을 먼저 표시합니다. 영역이 너무 넓으면 **고정하기**로 보호할 곳을 칠합니다. 직접 지정한 동작은 자동 평가와 구별합니다.

### 동작과 한계

- CPU 모드에서 `GET /`가 `selection`을 `point`로 알리면, 완료한 로컬 업로드에 한해 `GET /api/v1/renders/{job_id}/selection`으로 효과별 추천 좌표를 받습니다. 같은 주소에 `X-Cover-Guide`를 담아 `POST`하면 예상 영역 PNG를 받습니다. 입력 이미지, 모델 버전과 저장한 선택 자료가 일치해야 합니다. 지도 파일은 정적 URL로 제공하지 않습니다.

- `GET /`의 `engine`이 `student`일 때 `POST /api/v1/renders/upload?title=...`에 이미지 파일을 본문으로 보낼 수 있습니다. `Content-Type`은 이미지 형식과 일치시킵니다. 기존 곡 검색과 렌더 요청도 지원합니다. CPU 모드가 URL로 가져오는 이미지는 검색 공급자의 HTTPS 이미지 호스트로 한정됩니다.
- 요청마다 ID를 발급합니다. 같은 입력과 버전이 처리 중이면 `joined`가 참이고, 완성본을 재사용하면 `cache_hit`가 참입니다. 상태는 응답의 `poll_url`로 조회합니다. 같은 그림을 사용해도 트랙 정보는 요청별로 관리합니다.
- 파일 업로드에서만 [동작과 획의 JSON](inference/cover_motion/README.md#자동-생성-뒤에-원하는-범위를-지정하기)을 `X-Cover-Guide` 헤더로 지정할 수 있습니다. 입력의 정규화된 값이 달라지면 자동 결과와 별도로 저장됩니다. 브라우저에서 설정한 영역을 학습에 사용하지 않습니다.
- CPU 모드는 방향을 보정한 RGB 그림, 모델·추론 코드와 프리셋을 캐시 키에 반영합니다. 파일을 재사용할 때 영상과 썸네일의 SHA-256을 확인합니다. 진행률은 분석, 프레임 전달 수, 결과 저장 단계로 계산합니다. MP4 확인과 메타데이터 저장이 끝나야 100% 완료입니다.
- 생성 한 건은 별도 프로세스에서 동작합니다. CPU 모드의 `RENDER_TIMEOUT_SEC` 기본값은 60초이며 대기열에서 기다리는 시간은 별도입니다. 재시작으로 중단된 작업은 실패 처리하고 새 요청을 받습니다.
- CPU 모드의 기본 데이터 위치는 `outputs/cover-player`입니다. `RENDER_DATA_DIR`로 변경할 수 있습니다. 최근 기록 삭제 후에도 이미지와 영상은 남습니다. 동일한 서버 프로세스의 작업 대기열 한 개를 전제로 합니다. 인증, 사용자별 접근 제어, 분산 잠금, 보존 기간 정책이 없는 로컬 연구용 앱입니다. 루프백에서만 실행하세요.

## 프로젝트 소개
좋아하는 노래를 재생할 때, 앨범아트도 음악처럼 함께 살아 움직일 수 없을까에서 시작한 프로젝트입니다.  
한 장의 정적인 커버 이미지에 Live2D 스타일의 미세한 움직임을 더해, "듣는 경험"을 "보는 경험"으로 확장하는 것을 목표로 했습니다.

사용자는 곡을 검색하고 트랙을 선택하기만 하면 됩니다.  
그 이후에는 시스템이 앨범아트를 분석해 루프 가능한 MP4와 썸네일, 메타데이터(`meta.json`)를 자동으로 생성해 제공합니다.

---

## 결과물
예시 트랙: **MONKEY HOTEL - 잔나비**

| 원본 앨범아트 | 생성 결과 (Live2D Loop) |
|---|---|
| <img src="./assets/hotel_origin.jpg" alt="MONKEY HOTEL original album art" width="360" /> | <img src="./assets/hotel.gif" alt="MONKEY HOTEL live2d loop result" width="360" /> |

- 정적 앨범아트의 구도/텍스트를 유지한 채, 미세 모션이 반복되는 루프 영상으로 변환
- 결과물 형식: 최종 산출은 `MP4`이며, 문서에는 비교를 위해 `GIF`를 사용
- Demo URL: `<배포 링크>`

---

## 주요 기능
- iTunes 검색 기반 트랙 후보 조회(기본 상위 3개)
- YouTube Data API 기반 보조 메타 수집(임베드 URL/조회수) 및 점수화
- FastAPI 비동기 렌더 Job Queue 처리
- 이미지 바이트 + 워크플로우 버전 + 프리셋 기준 캐시 키 생성으로 중복 렌더 방지
- ComfyUI 워크플로우 호출 및 결과물 다운로드
- FFmpeg 후처리(`video.mp4` 정규화, 썸네일 `thumb.jpg` 생성)
- 렌더 상태 폴링(phase/progress/queue position) 및 히스토리 조회

---

## 핵심 문제와 해결
### 1) 앨범아트 정체성 유지
생성 결과가 아무리 화려해도 원본 앨범아트의 인물 비율이나 로고 위치가 달라지면, 사용자 입장에서는 "내가 고른 앨범"이라는 감각이 사라졌습니다.  
초기 실험에서 가장 많이 본 실패가 바로 이 지점이었고, 단순 프롬프트 튜닝만으로는 편차를 줄이기 어려웠습니다.

그래서 파이프라인의 기준을 "새 이미지를 만들기"가 아니라 "원본 구조를 유지한 채 미세 모션만 추가하기"로 잡았습니다.
- 앨범아트를 조건 이미지로 고정 입력해 프레임 생성의 기준축을 유지
- 카메라를 고정 구도로 제한해 줌/팬/틸트로 인한 프레이밍 변화 차단
- `WanVideoLoraSelectMulti`에서 LoRA 3종 동시 적용  
  (`livewallpaper_wan22_5b_TI2V_000005000.safetensors`, `live2d_wan2.2.safetensors`, `step-6450.safetensors`)
- 전용 학습 LoRA(`live2d_wan2.2`,`step-6450`)를 포함해 형태 보존과 Live2D 질감의 균형 확보

이후에는 원본 커버의 정체성을 유지하면서도 "움직이는 앨범아트"로 자연스럽게 인지되는 결과를 안정적으로 얻을 수 있었습니다.

### 2) 끊김 없는 루프(Seamless Loop)
루프 영상에서 가장 거슬리는 지점은 마지막 프레임이 처음 프레임으로 돌아가는 순간이었습니다.  
프레임별 품질이 좋아도 경계에서 속도와 위상이 어긋나면 점프 컷처럼 느껴졌고, 이건 별도 처리 없이는 해결되지 않았습니다.

우리는 루프 경계를 하나의 독립 문제로 보고, 전환 구간을 재구성한 뒤 보간하는 방식을 택했습니다.
- WhiteRabbit 계열 커스텀 노드 `PrepareLoopFrames` -> `AssembleLoopFrames`로 루프 조립용 시퀀스 구성
- `RIFE VFI`(multiplier 4)로 경계 구간 중간 프레임 보강
- `VHS_VideoCombine`으로 최종 영상화해 반복 재생 시 이질감 완화

그 결과, 여러 번 반복 재생해도 경계가 덜 튀는 자연스러운 loop 품질을 확보했습니다.

### 3) 긴 생성 시간과 중복 요청
렌더 1건이 수분 단위로 걸리다 보니, 같은 앨범아트 요청이 반복되면 대기열이 빠르게 길어졌습니다.  
사용자 입장에서는 "기다리고 있는데 또 기다린다"는 체감이 생겼고, 시스템 입장에서는 같은 작업을 반복하며 GPU를 낭비하게 됐습니다.

해결 방향은 명확했습니다. 중복 작업은 아예 실행하지 않고, 새로운 작업만 큐에서 처리하도록 흐름을 분리했습니다.
- 이미지 바이트 + `workflow_version` + `render_preset` 기반 캐시 키 생성으로 동일 입력 식별
- 캐시 히트는 즉시 `completed` 반환, 캐시 미스만 워커 큐로 전달
- `queued -> preparing -> prompting -> sampling -> assembling -> postprocessing -> done` 단계/진행률을 노출해 대기 체감 완화

이 구조로 바꾼 뒤에는 중복 요청 응답이 즉시 처리되고, GPU 자원을 실제 신규 생성 작업에 집중할 수 있었습니다.

---

## 시스템 아키텍처

<div align="center">
  <img src="./assets/architecture.png" alt="시스템 아키텍처 다이어그램" width="720" />
</div>

---

## 생성 파이프라인

<div align="center">
  <img src="./assets/pipeline.png" alt="생성 파이프라인 다이어그램" width="720" />
</div>


1. 사용자가 검색어 입력 후 트랙 선택
2. `POST /api/v1/renders`로 렌더 Job 생성
3. 백엔드가 앨범아트 다운로드 후 캐시 키 계산
4. 캐시 존재 시 즉시 결과 URL 반환
5. 캐시 미존재 시 입력 이미지를 ComfyUI input에 저장하고 큐에 적재
6. 워커가 ComfyUI `/prompt` 실행 후 진행률 수집
7. 완료 파일 다운로드 후 MP4 변환/썸네일 생성
8. `meta.json` 저장 및 상태 `completed`로 업데이트

상태(phase) 흐름:
`queued -> preparing -> prompting -> sampling -> assembling -> postprocessing -> done`

---

## ComfyUI 내부 파이프라인

<div align="center">
  <img src="./assets/ComfyUI_pipeline.png" alt="생성 파이프라인 다이어그램" width="720" />
</div>


---

## ComfyUI 설정 가이드
ComfyUI 설치/의존성/모델 배치 상세 문서는 `ComfyUI_guide/README.md`를 참고하세요.

기본 실행 전제:
- 실제 ComfyUI는 프로젝트 형제 폴더 `../ComfyUI`
- 경로/주소는 `.env`의 `COMFY_DIR`, `COMFY_INPUT_DIR`, `COMFY_BASE_URL`로 변경 가능

---

## API 개요
이 프로젝트는 아래 API들을 조합해 동작합니다.

- **iTunes Search API**: 곡/아티스트 검색 결과와 앨범아트 메타데이터 수집
- **YouTube Data API v3**: 임베드 가능한 영상 ID/조회수 기반 보조 신호 수집
- **ComfyUI API (HTTP + WebSocket)**: 프롬프트 실행(`/prompt`), 히스토리 조회(`/history/{prompt_id}`), 진행 상태 스트리밍(`/ws`)
- **내부 FastAPI API**: 검색, 렌더 생성, 상태 조회, 히스토리 관리 등 프론트엔드-백엔드 통신

---

## 팀원 소개

<table align="center">
  <tr>
    <td align="center">
      <img src="https://github.com/Subakmat.png" width="90"/><br/>
      <b>최호준</b><br/>
      <a href="https://github.com/Subakmat">@Subakmat</a><br/>
      <sub>LoRA 학습 설계</sub>
    </td>
    <td align="center">
      <img src="https://github.com/YangJH01.png" width="90"/><br/>
      <b>양지훈</b><br/>
      <a href="https://github.com/YangJH01">@YangJH01</a><br/>
      <sub>Loop 방식 설계</sub>
    </td>
    <td align="center">
      <img src="https://github.com/kjaewan.png" width="90"/><br/>
      <b>고재완</b><br/>
      <a href="https://github.com/kjaewan">@kjaewan</a><br/>
      <sub>웹 설계</sub>
    </td>
    <td align="center">
      <img src="https://github.com/Dae0Kkomi.png" width="90"/><br/>
      <b>고대영</b><br/>
      <a href="https://github.com/Dae0Kkomi">@Dae0Kkomi</a><br/>
      <sub>Workflow 설계</sub>
    </td>
  </tr>
</table>

---

## Future Work
- 모델 경량화(생성에 걸리는 시간 감소)
- DB 연결
- 오디오 정보도 받아서 오디오가 생성 이미지에 영향을 주도록 설정
- 16:9 해상도로도 출력할 수 있도록 지원
- ComfyUI에 의존하지 않는 자체 파이프라인 구축하기
