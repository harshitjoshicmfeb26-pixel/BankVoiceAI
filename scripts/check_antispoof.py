"""
Evaluate passive anti-spoofing (Silent-Face-Anti-Spoofing MiniFASNet) on one or more image files.

Usage:
    python scripts/check_antispoof.py path/to/image1.jpg [path/to/image2.jpg ...]
"""

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from inference import NoFaceDetectedError, PassiveLivenessChecker, SFaceAnalysis  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("Usage: python scripts/check_antispoof.py <image_path> [<image_path> ...]", file=sys.stderr)
        return 2

    analyzer = SFaceAnalysis()
    checker = PassiveLivenessChecker()

    exit_code = 0
    for raw_path in argv[1:]:
        start = time.perf_counter()
        try:
            extracted = analyzer.extract_face(raw_path)
            score = checker.score(extracted["bgr"], extracted["face_box"])
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            box_str = ",".join(str(int(round(v))) for v in extracted["face_box"])
            print(f"{raw_path}: real_score={score:.4f} face_box=[{box_str}] elapsed_ms={elapsed_ms:.1f}")
        except NoFaceDetectedError:
            print(f"{raw_path}: NO FACE DETECTED")
            exit_code = 1
        except Exception as exc:
            print(f"{raw_path}: ERROR ({exc})")
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
