import bz2
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

URL = "https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"
SHA256 = "7d6637b8f34ddb0c1363e09a4628acb34314019ec3566fd66b80c04dda6980f5"
DEFAULT = Path(__file__).resolve().with_name("shape_predictor_68_face_landmarks.dat")


def ensure_landmarks(path=DEFAULT):
    if path.is_file():
        return
    if path.resolve() != DEFAULT:
        raise FileNotFoundError(path)
    print("Downloading Dlib landmarks (64 MB)...")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        archive = Path(folder) / "model.bz2"
        with urlopen(URL, timeout=90) as src, archive.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Dlib archive checksum mismatch. Retry the download.")
        model = archive.with_suffix(".dat")
        with bz2.open(archive) as src, model.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        model.replace(path)


if __name__ == "__main__":
    ensure_landmarks()
