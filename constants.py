from pathlib import Path
import sys

# Root
ROOT_FOLDER = (Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(__file__).resolve().parent)

# Video processing
MODEL_PATH = "yolov8n.pt"
OUTPUT_PATH = "output.mp4"
EVENTS_PATH = "events.csv"
SUMMARY_PATH = "summary.txt"

MIN_APPROACH_SECONDS = 1.5
GRACE_SECONDS = 4.0
EMPTY_CONFIRM_SECONDS = 2.0
FRAME_STEP = 4
MAX_MINUTES = 15

MAX_TABLES = 1
MOTION_AREA_THRESHOLD = 0.001
MOTION_HISTORY_SIZE = 5

# Logs
LOGS_FOLDER = ROOT_FOLDER / "log"
LOGS_FOLDER.mkdir(parents=True, exist_ok=True)