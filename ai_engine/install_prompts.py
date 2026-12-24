"""Split the 22-second IntelliDrive recording into offline Windows prompts."""
import argparse
import wave
from pathlib import Path

from ai_engine.driver_alert import VOICE_DIR


def install(source, directory=VOICE_DIR):
    names = ("eyes", "forward", "phone", "countdown", "simulated", "cancelled")
    cuts = (0, 3.15, 6, 9.1, 13.55, 18.65, 22)
    with wave.open(str(source), "rb") as recording:
        rate = recording.getframerate()
        if abs(recording.getnframes() / rate - 22) > 0.05:
            raise ValueError("Expected the 22-second IntelliDrive prompt recording.")
        directory.mkdir(exist_ok=True, parents=True)
        for name, start, end in zip(names, cuts, cuts[1:]):
            recording.setpos(round(start * rate))
            with (directory / (name + ".wav")).open("xb") as output:
                with wave.open(output, "wb") as clip:
                    clip.setparams(recording.getparams())
                    clip.writeframes(recording.readframes(round((end - start) * rate)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    install(parser.parse_args().recording)
