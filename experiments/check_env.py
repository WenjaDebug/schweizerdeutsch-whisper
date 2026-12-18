"""Prüft, ob die Umgebung für Schweizerdeutsch-Whisper bereit ist.

Aufruf:  python check_env.py            (schneller Check)
         python check_env.py --whisper  (lädt zusätzlich whisper-tiny, ca. 150 MB)
"""
import platform
import shutil
import sys

ok = True


def check(name, fn):
    global ok
    try:
        info = fn()
        print(f"  OK    {name}" + (f"  ({info})" if info else ""))
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"  FEHLER {name}: {type(e).__name__}: {e}")


print(f"Python {sys.version.split()[0]} auf {platform.machine()}")
if sys.version_info < (3, 10):
    ok = False
    print("  FEHLER Python ist zu alt, bitte 3.11 oder 3.12 nehmen")
if platform.machine() != "arm64":
    print("  HINWEIS kein arm64: läuft Python unter Rosetta? Dann gibt es kein MPS.")

print("\nPakete:")
for mod in ["torch", "torchaudio", "transformers", "datasets", "accelerate",
            "evaluate", "jiwer", "sacrebleu", "librosa", "soundfile",
            "sklearn", "pandas", "gradio"]:
    check(mod, lambda m=mod: getattr(__import__(m), "__version__", "?"))

print("\nffmpeg:")
check("ffmpeg im PATH", lambda: shutil.which("ffmpeg") or (_ for _ in ()).throw(
    FileNotFoundError("brew install ffmpeg")))

print("\nGPU (MPS):")


def mps_test():
    import torch
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS nicht verfügbar, Training läuft dann nur auf der CPU")
    a = torch.randn(512, 512, device="mps")
    return f"Matrixprodukt auf MPS ok, Summe={float((a @ a).sum()):.1f}"


check("torch.backends.mps", mps_test)

print("\nMetriken:")


def metric_test():
    import jiwer
    import sacrebleu
    ref = ["ich gehe morgen nach hause"]
    hyp = ["ich gehe morgen nachhause"]
    wer = jiwer.wer(ref, hyp)
    bleu = sacrebleu.corpus_bleu(hyp, [ref]).score
    return f"WER={wer:.2f}, BLEU={bleu:.1f}"


check("jiwer + sacrebleu", metric_test)

if "--whisper" in sys.argv:
    print("\nWhisper-tiny:")

    def whisper_test():
        import numpy as np
        from transformers import pipeline
        asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny",
                       device="mps")
        audio = np.zeros(16000, dtype=np.float32)  # 1 s Stille
        out = asr({"raw": audio, "sampling_rate": 16000},
                  generate_kwargs={"language": "german", "task": "transcribe"})
        return f"Modell lädt und läuft, Ausgabe auf Stille: {out['text']!r}"

    check("openai/whisper-tiny", whisper_test)

print("\n" + ("Alles bereit." if ok else "Es gibt Fehler, siehe oben."))
sys.exit(0 if ok else 1)
