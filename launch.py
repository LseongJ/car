"""최종 과제 실행 파일. 로컬 디버깅과 채점 서버 모두 이 파일을 실행합니다.

    python launch.py                  로컬 시뮬레이터 + 자율주행 코드 (매번 새 맵)
    python launch.py --seed 1234      같은 맵 다시 실행
    python launch.py --headless --max-steps 100   화면 없이 짧게 통신 확인

라이브러리는 requirements.txt에 적으세요. 실행 전에 자동으로 설치합니다.
"""
import sys

# =====================
# ======= TODO ========
# =====================
# 자율주행 프로그램 실행 명령. 다른 파일이나 실행 방식을 쓰려면 이 줄만 바꾸세요.
CONTROLLER = [sys.executable, '-u', 'controller.py']


# ===================================================
# ===== 공통 실행 부분 (DO NOT MODIFY / 수정 X) =====
# ===================================================
import hashlib
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
REQUIREMENTS = HERE/'requirements.txt'
# 로컬 시뮬레이터(3D 카메라, 화면 표시)에만 필요한 패키지입니다.
SIMULATOR_PACKAGES = ['panda3d==1.10.16', 'opencv-python==4.11.0.86']


def pip_install(arguments):
    # stdout은 제어값 전용입니다. 설치 로그는 stderr로 보냅니다.
    subprocess.run([sys.executable, '-m', 'pip', 'install', *arguments], stdout=sys.stderr, check=True)


def requirement_lines():
    if not REQUIREMENTS.is_file():
        return []
    lines = (line.split('#', 1)[0].strip() for line in REQUIREMENTS.read_text(encoding='utf-8').splitlines())
    return [line for line in lines if line]


def install(packages=()):
    """requirements.txt와 추가 패키지를 설치합니다. 로컬에서는 내용이 같으면 다시 설치하지 않습니다."""
    items = [*packages, *requirement_lines()]
    if not items:
        return
    marker = Path(sys.prefix)/'.assignment3-installed'
    digest = hashlib.sha256('\n'.join(items).encode()).hexdigest()
    if marker.is_file() and marker.read_text() == digest:
        return
    if packages:
        pip_install(list(packages))
    if requirement_lines():
        pip_install(['-r', str(REQUIREMENTS)])
    marker.write_text(digest)


def run_controller():
    os.chdir(HERE)
    if os.name == 'nt':
        raise SystemExit(subprocess.run(CONTROLLER).returncode)
    os.execvp(CONTROLLER[0], CONTROLLER)


def local(arguments):
    venv = HERE.parent/'assignment1'/'.venv'
    python = venv/('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    if not python.is_file():
        raise SystemExit('먼저 과제 1의 assignment1/.venv 환경을 설치하세요.')
    if Path(sys.prefix).resolve() != venv.resolve():
        # 과제 1 가상환경의 Python으로 이 파일을 다시 실행합니다.
        raise SystemExit(subprocess.run([str(python), str(Path(__file__).resolve()), *arguments]).returncode)
    install(SIMULATOR_PACKAGES)
    # 로컬 실행기가 자율주행 프로그램을 자식 프로세스로 실행합니다.
    command = [sys.executable, str(HERE/'env'/'local.py'), *arguments,
               '--', sys.executable, '-u', str(Path(__file__).resolve()), '--controller']
    raise SystemExit(subprocess.run(command, cwd=HERE).returncode)


if __name__ == '__main__':
    if os.environ.get('ASSIGNMENT3_DEVICE'):
        # 채점 서버: 서버 소유 시뮬레이터·채점기가 별도 프로세스로 실행 중입니다.
        # 제출물은 라이브러리 설치 후 카메라 입력과 제어값 출력만 연결합니다.
        install()
        run_controller()
    elif sys.argv[1:] == ['--controller']:
        run_controller()
    else:
        local(sys.argv[1:])
