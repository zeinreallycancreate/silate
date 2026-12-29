import hashlib
import re
import tomllib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = ROOT / "settings.toml"
MODELS = ROOT / "models"


@dataclass(frozen=True)
class Config:
    studio: bool = False
    camera: int = 0
    camera_width: int = 1280
    sensitivity: float = 1.0
    correct_light: bool = True
    second_pass: bool = True
    hotkey: str = "F8"
    pause_seconds: float = 0.85
    auto_paste: bool = True
    beam: int = 30
    device: str = "auto"
    words: tuple[str, ...] = ()
    ollama: str = ""


def load(path=SETTINGS):
    with path.open("rb") as f:
        data = tomllib.load(f)
    options = {}
    for section in ("internal", "capture", "recognition"):
        options.update(data.get(section, {}))
    cfg = Config(**options)
    if (
        type(cfg.studio) is not bool
        or type(cfg.auto_paste) is not bool
        or type(cfg.camera) is not int
        or cfg.camera < 0
        or type(cfg.camera_width) is not int
        or cfg.camera_width not in (640, 1280, 1920)
        or type(cfg.correct_light) is not bool
        or type(cfg.second_pass) is not bool
        or type(cfg.sensitivity) not in (float, int)
        or not 0.6 <= cfg.sensitivity <= 1.8
        or not re.fullmatch(r"F([1-9]|1[012])|off", cfg.hotkey)
        or not 0.35 <= cfg.pause_seconds <= 4
        or type(cfg.beam) is not int
        or not 2 <= cfg.beam <= 60
        or cfg.device not in ("cpu", "auto", "cuda")
        or not isinstance(cfg.ollama, str)
        or not isinstance(cfg.words, (list, tuple))
        or not all(isinstance(word, str) and word.strip() for word in cfg.words)
    ):
        raise ValueError(
            "Check camera, width (640/1280/1920), sensitivity (0.6–1.8), hotkey, pause (0.35–4 s), beam (2–60), words and switches."
        )
    return cfg


HF = "https://huggingface.co/Amanvir/"
FILES = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    ),
    "vsr/model.json": (
        HF + "LRS3_V_WER19.1/resolve/main/model.json",
        "e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f",
    ),
    "vsr/model.pth": (
        HF + "LRS3_V_WER19.1/resolve/main/model.pth",
        "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3",
    ),
    "lm/model.json": (
        HF + "lm_en_subword/resolve/main/model.json",
        "6e2d2004e4066af3e5a3d74c53b0d648fd53904da07178671d1cbe28a206d548",
    ),
    "lm/model.pth": (
        HF + "lm_en_subword/resolve/main/model.pth",
        "c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18",
    ),
}


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected


def prepare(report, download=False):
    """Resume interrupted transfers. Only expose complete, verified weights to torch."""
    for name, (url, expected) in FILES.items():
        path = MODELS / name
        report(f"Verifying {name}")
        if valid(path, expected):
            continue
        if not download:
            return False
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".part")
        if not valid(temp, expected):
            offset = temp.stat().st_size if temp.exists() else 0
            request = urllib.request.Request(url)
            if offset:
                request.add_header("Range", f"bytes={offset}-")
            try:
                response = urllib.request.urlopen(request, timeout=60)
            except urllib.error.HTTPError as exc:
                if exc.code != 416:
                    raise
                response = urllib.request.urlopen(url, timeout=60)
            with response, temp.open("ab" if response.status == 206 else "wb") as f:
                while block := response.read(1024 * 1024):
                    f.write(block)
                    report(f"Downloading {name}  ·  {f.tell() / 1e6:.0f} MB")
            if not valid(temp, expected):
                temp.unlink()
                raise ValueError(f"Checksum mismatch for {name}. Retry the download.")
        temp.replace(path)
    return True
