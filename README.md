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

## Windows PC 로컬 빠른 실행 (3단계)

### 1. 파일 다운로드
[GitHub Releases](https://github.com/stimzerg/KoreaBoxingAnalysis/releases)에서 최신 릴리스의 아래 두 파일을 같은 폴더에 받습니다.
- `KoreaBoxingAnalysis.exe`
- `setup-windows-local.ps1`

### 2. 런타임 자동 준비 (PowerShell)
해당 폴더에서 PowerShell을 열고 아래 명령을 실행합니다.

```powershell
pwsh -ExecutionPolicy Bypass -File .\setup-windows-local.ps1 -InstallFfmpeg
```

- `KoreaBoxingAnalysis.exe`의 SHA-256 무결성 검증
- `data\runtime\onnxruntime\`에 Microsoft 공식 ONNX Runtime DirectML(v1.20.1, MIT) 자동 배치 (`-OrtProvider cpu` 옵션으로 CPU 버전 선택 가능)
- `ffmpeg`/`ffprobe` 확인 및 `winget` 설치 지원

### 3. 실행 및 선택적 AI·포즈 모델 연결

1. **포즈 ONNX 모델 배치 (`data\models\pose\`):**
   - 개인 테스트용(AGPL-3.0): `python tools/export_onnx.py --model yolo26n-pose --output-dir data\models\pose`
   - 상업/배포용(Apache-2.0): `rtmpose-m.onnx` + `rtmdet-m-person.onnx` 배치 (`python tools/export_onnx.py --model rtmpose-m` 참고)
2. **로컬 무료 비전 AI 코칭(선택):** [Ollama](https://ollama.com) 설치 후 `ollama pull gemma4:e4b` 실행 (미설치 시에도 내장 오프라인 룰 코치·캘린더·비교 뷰·드릴 타이머가 모두 동작합니다)
3. **앱 실행:**
   - 탐색기에서 `KoreaBoxingAnalysis.exe`를 **더블클릭**하면 콘솔(검은 창) 없이 **네이티브 데스크톱 창(Microsoft Edge WebView2)**이 바로 열리며, 창을 닫으면 백그라운드 서버도 함께 종료됩니다.
   - 포터블 데이터 저장(`./data`)이나 외부 브라우저 실행이 필요할 때만 아래 옵션을 사용합니다:

```powershell
.\KoreaBoxingAnalysis.exe --portable            # exe 옆 data\ 폴더에 데이터 저장
.\KoreaBoxingAnalysis.exe --browser             # 네이티브 창 대신 기본 브라우저로 열기
.\KoreaBoxingAnalysis.exe --no-browser          # 창 없이 로컬 서버만 실행 (Ctrl+C 종료)
```

(`--port 9000`, `--data-dir <PATH>` 옵션 지원 · 기본 포트 `8765`가 이미 사용 중이면 자동으로 빈 포트를 선택합니다.)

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
