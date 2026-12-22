from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
CONFIG_DIR.mkdir(exist_ok=True)

import ultralytics

original = (
    Path(ultralytics.__file__).parent
    / "cfg" / "trackers" / "bytetrack.yaml"
)

with open(original, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

config["track_buffer"] = 60

output = CONFIG_DIR / "bytetrack_custom.yaml"

with open(output, "w", encoding="utf-8") as f:
    yaml.safe_dump(config, f, sort_keys=False)

print("Custom ByteTrack configuration created:")
print(output)
print("\nConfiguration:")
print(yaml.safe_dump(config, sort_keys=False))
