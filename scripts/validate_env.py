import sys
import importlib.metadata

def check(name, import_fn):
    try:
        version = import_fn()
        print(f"  PASS  {name:<20} {version}")
    except Exception as e:
        print(f"  FAIL  {name:<20} {e}")

def pkg_version(pkg):
    return importlib.metadata.version(pkg)

print(f"Python {sys.version}\n")

# Import torch/vision/audio before speechbrain to avoid lazy-import interference
check("torch",         lambda: __import__("torch").__version__)
check("torchvision",   lambda: __import__("torchvision").__version__)
check("torchaudio",    lambda: __import__("torchaudio").__version__)
check("opencv-python", lambda: __import__("cv2").__version__)
check("mediapipe",     lambda: __import__("mediapipe").__version__)
check("feat",          lambda: pkg_version("feat"))
check("speechbrain",   lambda: __import__("speechbrain").__version__)
check("librosa",       lambda: __import__("librosa").__version__)
check("whisper",       lambda: __import__("whisper").__version__)
check("soundfile",     lambda: __import__("soundfile").__version__)
check("numpy",         lambda: __import__("numpy").__version__)
check("scipy",         lambda: __import__("scipy").__version__)
