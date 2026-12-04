"""제출용 ZIP 만들기: python tools/make_zip.py -> submission.zip (루트에 launch.py)

포함: launch.py, requirements.txt, controller.py, perception.py, odom_spine.py, perspective_net.onnx, env/
제외: tools/, output/, .git, __pycache__, *.pyc, .venv, README.md, ASSIGNMENT_README.md
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INCLUDE = [
    "launch.py",
    "requirements.txt",
    "controller.py",
    "perception.py",
    "odom_spine.py",
    "perspective_net.onnx",
    "env",
]
SKIP_PARTS = {"__pycache__", ".git", "output", ".venv"}

out = ROOT / "submission.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for name in INCLUDE:
        p = ROOT / name
        if not p.exists():
            raise FileNotFoundError(f"필수 제출 파일이 없습니다: {p}")
        files = [p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()]
        for f in sorted(files):
            if SKIP_PARTS & set(f.relative_to(ROOT).parts) or f.suffix == ".pyc":
                continue
            z.write(f, f.relative_to(ROOT).as_posix())

size_mib = out.stat().st_size / (1024 * 1024)
with zipfile.ZipFile(out, "r") as z:
    assert "launch.py" in z.namelist(), "launch.py가 ZIP 루트에 없습니다."
print(f"Created {out} ({size_mib:.2f} MiB <= 300 MiB)")
