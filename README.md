# mjlab-oculus-teleop

Quest 2 오른손 컨트롤러로 mjlab의 YAM 로봇팔과 그리퍼를 조종합니다. PC 브라우저에서 큐브와 로봇을 보며 조작하는 USB 데모입니다. 물리 시뮬레이션은 PC에서 실행합니다.

## 시작

Ubuntu x86_64 PC, 데이터 전송용 USB 케이블, 충전된 Quest 2와 오른손 Touch 컨트롤러를 준비하세요. 인터넷 연결과 최초 시스템 패키지 설치 권한이 필요합니다. NVIDIA GPU가 감지되면 mjlab의 CUDA 12.8 환경을 선택하고, 그 외에는 CPU 환경을 선택합니다. 첫 설치는 PyTorch 패키지 다운로드와 Warp 커널 컴파일 때문에 오래 걸릴 수 있습니다.

1. 휴대폰의 Meta Horizon 앱에서 Quest 2를 페어링하세요. 인증된 Meta 개발자 팀 계정으로 헤드셋 설정에서 Developer Mode를 켭니다.
2. Quest 2를 PC에 USB로 연결하고 헤드셋 안에서 USB 디버깅을 승인하세요.
3. GitHub 인증이 설정된 PC에서 실행하세요.

```bash
git clone https://github.com/joonhyung-lee/mjlab-oculus-teleop.git
cd mjlab-oculus-teleop
bash setup.sh
```

스크립트가 필요한 시스템 패키지와 uv를 준비하고 프로젝트 루트에 `.venv`를 만듭니다. mjlab v1.6.0의 고정 커밋과 upstream uv.lock을 사용합니다. Berkeley RAIL APK의 SHA-256을 검증한 후 선택한 Quest에 앱이 없으면 설치하고 실행합니다. 다시 실행할 때는 다운로드와 환경을 재사용합니다.

## 조종

터미널에 표시된 Viser 주소를 PC 브라우저에서 엽니다. 헤드셋을 착용하고 시작 방향을 정면으로 맞춥니다. 모니터를 확인하는 동안 추적이 꺼지면 뷰어의 입력 상태가 바뀝니다.

| 입력 | 동작 |
| --- | --- |
| 오른손 측면 그립을 누른 채 이동 | 누른 순간을 기준으로 상대 이동량을 손끝 XYZ 목표에 반영 |
| 그립을 누른 채 검지 트리거 조작 | 깊게 누를수록 그리퍼가 닫힘 |
| 그립 놓기 | 마지막 목표 위치와 그리퍼 너비 유지. 손을 편한 곳으로 옮겨 다시 잡을 수 있음 |
| Ctrl+C | PC 프로그램 종료 |

팔 링크에는 중력 보상을 적용합니다. 큐브에는 원래 환경의 중력과 접촉 물리가 적용됩니다.

Quest의 오른쪽·위·뒤 축을 로봇의 -Y·+Z·-X에 대응시킵니다. 첫 확인은 오른손을 위로 10 cm 움직여 목표 축 표시와 팔 끝이 함께 올라가는지 보는 것입니다. 작업공간 밖에선 목표와 팔 끝이 벌어질 수 있습니다. 이 버전은 위치 제어를 제공하며 손목 회전 제어, 헤드셋 내 시뮬레이션 영상 및 시연 파일 기록은 포함하지 않습니다.

## 확인 및 문제 해결

| 명령 | 확인하는 내용 |
| --- | --- |
| `bash setup.sh --install-only` | 헤드셋 없이 uv 환경과 APK 다운로드 |
| `bash setup.sh --smoke` | 헤드셋 없이 YAM 환경을 생성하고 목표를 4 cm 올려 실제 시뮬레이션 응답 확인 |
| `bash setup.sh --reader` | Quest 앱 실행 후 오른손 위치, 그립, 트리거만 출력 |
| `python3 -m unittest -v test_quest` | 표준 라이브러리만으로 입력 파서, 좌표 변환, USB 스트림 시간 초과 테스트 |
| `adb devices -l` | USB 상태 확인. 여러 기기가 연결됐으면 `ANDROID_SERIAL=기기번호 bash setup.sh` 실행 |

- `unauthorized`가 보이면 헤드셋 안의 USB 디버깅 승인 창을 확인하세요. 장치 목록이 비어 있으면 데이터 케이블과 Developer Mode를 확인하세요.
- `no permissions`가 보이면 Ubuntu Android udev 규칙과 사용자 그룹을 확인하고 USB를 다시 연결하세요.
- `Waiting for tracking`이 지속되면 헤드셋을 착용하고 컨트롤러를 깨운 뒤 `--reader`로 확인하세요. APK 설치가 Horizon OS 정책 또는 버전 호환성 때문에 실패하면 터미널의 ADB 오류를 확인하세요.
- 초기 실행에서는 mjlab 및 PyTorch 다운로드를 위한 디스크 공간이 필요합니다. Viser는 PC의 루프백 주소에서 열립니다.

[Meta 개발자 모드](https://developers.meta.com/vr/documentation/native/android/mobile-device-setup/) · [RAIL Oculus Reader](https://github.com/rail-berkeley/oculus_reader) · [mjlab](https://github.com/mujocolab/mjlab)
