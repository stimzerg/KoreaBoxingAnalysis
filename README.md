# KoreaBoxingAnalysis

1:1 고정 카메라 복싱 스파링 영상을 로컬 PC에서 분석·코칭해 주는 **단일 Rust 실행 파일 + 내장 React/TypeScript 웹 UI** 애플리케이션입니다.

## 주요 기능

- **자동 라운드 분할 & 코너 배정:** 타이머 부저/벨 음향(STFT) 기반 라운드 자동 구분, 홍/청 코너 기둥 색 기반 배정 및 1클릭 홍↔청 스왑
- **스켈레톤 추적 & 정량 지표:** `ONNX Runtime`(CPU / DirectML / CUDA) 기반 포즈 추적, 펀치 수·유형·속도·가드 유지율·가드 드롭·팔 회수 시간·이동량·히트맵 산정
- **홍/청 양 코너 한국어 AI 코칭:** 로컬 무료 비전 LLM(`Gemma 4 E4B` / `12B` · Ollama 또는 `llama-server`), `LM Studio`, 공식 CLI(`Claude`/`Codex`/`Gemini`), 클라우드 API 키, 오프라인 내장 룰 코치 폴백
- **캘린더 & 성장 추적:** 촬영일 자동 추출, 월간/주간 캘린더, 미션 자동 채점, oEmbed 검증 프로 복싱 롤모델 YouTube 임베드
- **Before / After 비교 뷰 (`/compare`):** 두 세션 동기화 듀얼 영상·스켈레톤 재생, 오프셋 고정, 프레임 스텝, 지표 변화량(개선/하락), 히트맵 비교
- **복싱 드릴 라운드 타이머 (`/timer`):** Web Audio 벨·10초 경고 클랩·한국어 TTS 음성 안내, 프리셋/커스텀 인터벌, AI 추천 드릴 1클릭 루틴 연동
- **상업용 Apache-2.0 교체 옵션:** 개인 평가용 `yolo26n-pose` 외에 Apache-2.0 `rtmpose-m` + `rtmdet-m-person` (또는 `yolox-s-person`) Top-Down SimCC 엔진으로 무코드 전환 지원

---

## Windows PC 빠른 실행 (수동 설치 없음)

### 1. 실행 파일 다운로드 & 더블클릭
[GitHub Releases](https://github.com/stimzerg/KoreaBoxingAnalysis/releases)에서 **`KoreaBoxingAnalysis.exe`** 하나만 받아 더블클릭하면 콘솔(검은 창) 없이 **네이티브 데스크톱 창(Microsoft Edge WebView2)**이 바로 열립니다. (창을 닫으면 백그라운드 서버도 함께 종료됩니다.)

### 2. 원클릭 자동 설치
- 첫 영상 분석 화면에서 **`필수 구성 원클릭 자동 설치`**를 누르거나 곧바로 **`분석 시작`**을 누르면, 누락된 `FFmpeg + FFprobe`, `ONNX Runtime CPU`, `YOLO11n-Pose`(또는 상업용 Apache-2.0 `RTMPose-M + YOLOX-S`)를 SHA-256 검증과 함께 자동 다운로드·압축 해제하고 바로 분석을 시작합니다.
- 무료 로컬 비전 AI 코칭이 필요하면 **`AI·런타임 설정 → 로컬 무료 비전 AI 원클릭 설치 (Gemma 4 E4B)`** 버튼으로 `llama-server` + `Gemma 4 E4B` + `mmproj`까지 앱 안에서 설치할 수 있습니다. (미설치 시에도 내장 오프라인 룰 코치가 동작합니다.)
- **참고:** 선택적으로 포터블 폴더(`./data`)나 외부 브라우저가 필요할 때만 아래 옵션을 사용합니다.

```powershell
.\KoreaBoxingAnalysis.exe --portable            # exe 옆 data\ 폴더에 데이터 저장
.\KoreaBoxingAnalysis.exe --browser             # 네이티브 창 대신 기본 브라우저로 열기
.\KoreaBoxingAnalysis.exe --no-browser          # 창 없이 로컬 서버만 실행 (Ctrl+C 종료)
```

(`--port 9000`, `--data-dir <PATH>` 옵션 지원 · 기본 포트 `8765`가 이미 사용 중이면 자동으로 빈 포트를 선택합니다.)

*(CLI 자동화/오프라인 준비용 스크립트 [scripts/setup-windows-local.ps1](scripts/setup-windows-local.ps1)도 계속 제공됩니다.)*

---

## 소스에서 직접 빌드

사전 요구사항: Rust stable, Node.js 22, pnpm 12, (선택) ffmpeg/ffprobe

```bash
pnpm --dir web install --frozen-lockfile
pnpm --dir web build
cargo run -p boxing-app --features onnx-dynamic -- --mode local --portable
```

## 관련 문서 및 도구

- Windows 코드 서명 파이프라인 가이드: [docs/windows-code-signing.md](docs/windows-code-signing.md)
- 포즈 모델 ONNX 변환·해시 생성 도구: [tools/export_onnx.py](tools/export_onnx.py)
- YouTube 롤모델 카탈로그 oEmbed 검증 도구: [tools/verify_youtube_catalog.py](tools/verify_youtube_catalog.py)

## 라이선스

저장소 소스 코드는 Apache-2.0 라이선스입니다. `YOLO26-Pose` 가중치(AGPL-3.0), `ffmpeg`(LGPL/GPL 외부 서브프로세스), 선택형 NVIDIA 모델(`OpenMDW-1.1`) 등은 저장소에 포함하지 않고 외부에서 개별 배치합니다.
