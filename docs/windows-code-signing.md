# Windows 코드 서명 운영 가이드

외부 회원 배포 시 Windows SmartScreen 경고를 줄이고 실행 파일 무결성을 보장하기 위한 Authenticode 코드 서명 파이프라인 안내입니다.

## 지원 방식

1. **Azure Artifact Signing (권장 · 클라우드 HSM / 개인·기업 배포)**
   - 로컬에 `.pfx` 개인키를 보관할 필요가 없으며, GitHub Actions에서 OIDC 또는 서비스 주체 자격증명으로 단기 인증서를 발급받아 서명합니다.
2. **OV / EV 코드 서명 인증서 (`.pfx` 파일)**
   - GitHub Secrets에 Base64로 인코딩한 `.pfx`와 비밀번호를 저장하거나, 개발자 PC에서 직접 서명합니다.
3. **자격증명 미설정 시 (`auto` 모드)**
   - 일반 `main`/PR 빌드는 `dist/signing-status.txt`에 `status=unsigned`를 기록하고 통과합니다.
   - 릴리스 태그(`v*`) 배포를 **필수 서명**으로 강제하려면 GitHub Repository Variable `REQUIRE_WINDOWS_SIGNING=true`를 설정하세요.

## GitHub Secrets / Variables 설정

`Settings → Secrets and variables → Actions`에 필요한 값만 등록합니다.

### 옵션 A: PFX 인증서

| 구분 | 이름 | 설명 |
|---|---|---|
| Secret | `WINDOWS_SIGN_CERT_BASE64` | `.pfx` 파일을 Base64로 인코딩한 문자열 (개행 무관) |
| Secret | `WINDOWS_SIGN_CERT_PASSWORD` | `.pfx` 비밀번호 (비밀번호가 없으면 비워 둠) |
| Variable | `REQUIRE_WINDOWS_SIGNING` | `true` 설정 시 `v*` 태그 빌드에서 미서명 상태를 실패 처리 |

Windows PowerShell에서 Base64 생성 예시:

```powershell
[Convert]::ToBase64String([IO.File]::ReadAllBytes("C:\secure\codesign.pfx")) | Set-Clipboard
```

### 옵션 B: Azure Artifact Signing

| 구분 | 이름 | 설명 |
|---|---|---|
| Secret | `AZURE_SIGNING_ENDPOINT` | 예: `https://eus.codesigning.azure.net/` |
| Secret | `AZURE_SIGNING_ACCOUNT` | Artifact Signing 계정 이름 |
| Secret | `AZURE_SIGNING_CERT_PROFILE` | 인증서 프로필 이름 |
| Secret | `AZURE_TENANT_ID` | Microsoft Entra 테넌트 ID |
| Secret | `AZURE_CLIENT_ID` | 서비스 주체 애플리케이션(클라이언트) ID |
| Secret | `AZURE_CLIENT_SECRET` | 서비스 주체 클라이언트 시크릿 |
| Variable | `REQUIRE_WINDOWS_SIGNING` | `true` 설정 시 `v*` 태그 빌드에서 미서명 상태를 실패 처리 |

> **보안 주의:** `.pfx`, 비밀번호, 클라이언트 시크릿은 절대 저장소에 커밋하지 마세요. CI 워크플로는 모든 시크릿을 `env:`로만 전달하고, 임시 `.pfx`/메타데이터 파일은 `finally` 블록에서 즉시 삭제합니다.

## 로컬 빌드 · 서명 · 검증 명령

### 1) 빌드 + 서명 일괄 실행 (PFX 파일)

```powershell
$env:WINDOWS_SIGN_CERT_PASSWORD = "<password>"
pwsh ./scripts/build-windows-portable.ps1 -Sign -SignMode pfx -CertPath "C:\secure\codesign.pfx" -RequireSigned
```

### 2) Windows 인증서 저장소(Thumbprint) 서명

```powershell
pwsh ./scripts/build-windows-portable.ps1 -Sign -SignMode thumbprint -Thumbprint "<SHA1_THUMBPRINT>" -RequireSigned
```

### 3) 기존 실행 파일 서명 검증

```powershell
pwsh ./scripts/sign-windows-binary.ps1 -BinaryPath dist/KoreaBoxingAnalysis.exe -VerifyOnly -StatusOutPath dist/signing-status.txt
Get-AuthenticodeSignature -FilePath dist/KoreaBoxingAnalysis.exe | Format-List Status, StatusMessage, SignerCertificate
```

### 4) 서명 없이 스크립트 건너뛰기 테스트

```powershell
pwsh ./scripts/sign-windows-binary.ps1 -BinaryPath dist/KoreaBoxingAnalysis.exe -Mode skip -StatusOutPath dist/signing-status.txt
```

## CI 산출물

GitHub Actions `KoreaBoxingAnalysis-win-x64-portable` 아티팩트 및 릴리스에는 다음 3개 파일이 포함됩니다.

- `KoreaBoxingAnalysis.exe` — 40 MB 이하 단일 포터블 실행 파일 (서명 후 용량 및 SHA-256 재계산)
- `KoreaBoxingAnalysis.exe.sha256` — 최종(서명 반영) 실행 파일의 SHA-256 체크섬
- `signing-status.txt` — `status=signed` 또는 `status=unsigned`, 타임스탬프, 서명자 정보
