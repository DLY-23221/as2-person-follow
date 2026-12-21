"""Run the same warm-up used by AS2 follow, with synthetic inputs on CPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from preview50 import settings, vision_for

if __name__ == "__main__":
    vision_for(settings(), "cpu", 640)
    print("YOLO / BoT-SORT / ReID CPU warm-up OK")
