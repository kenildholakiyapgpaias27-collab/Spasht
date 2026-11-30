"""Live mode: talk into your microphone and Spasht re-speaks each phrase in the chosen accent into a
virtual microphone, which Google Meet (or Zoom, Teams) uses as its mic.

    your mic -> phrase detector -> voice to text -> accent voice -> (your voice) -> virtual mic -> Meet

This is phrase mode, not instant: Spasht waits for a short pause, converts that phrase, then plays it.
Measured on an Apple M-series Mac: about 1.5 s behind with a stock voice, about 4-6 s in your own voice.

Virtual microphone: BlackHole on macOS, VB-Cable on Windows, a PipeWire/PulseAudio null sink on Linux.
In Meet: Settings > Audio > Microphone > the virtual device.

    python -m spasht.live --list-devices
    python -m spasht.live --output "BlackHole 2ch" --accent uk
"""
import argparse
import logging
import queue
import threading
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("spasht.live")

SR = 16000                  # microphone sample rate used for detection and speech-to-text
FRAME = 480                 # 30 ms frames
VIRTUAL_HINTS = ("blackhole", "vb-audio", "cable input", "virtual", "loopback", "soundflower", "spasht", "null")


# ---------- phrase detection ----------

class Segmenter:
    """Cuts a stream of 30 ms frames into phrases at natural pauses.

    Energy-based with an adaptive noise floor, so it copes with quiet rooms and fans alike. A phrase
    ends after `end_silence` seconds of quiet, or is cut at `max_phrase` seconds so long monologues
    still come through in pieces.
    """

    def __init__(self, sr: int = SR, frame: int = FRAME, end_silence: float = 0.6, min_speech: float = 0.45,
                 max_phrase: float = 12.0, pre_roll: float = 0.3, min_level: float = 0.006):
        self.sr, self.frame = sr, frame
        self.fps = sr / frame
        self.end_frames = int(end_silence * self.fps)
        self.min_frames = int(min_speech * self.fps)
        self.max_frames = int(max_phrase * self.fps)
        self.pre = int(pre_roll * self.fps)
        self.min_level = min_level
        self.noise = min_level
        self._buf: list[np.ndarray] = []
        self._ring: list[np.ndarray] = []
        self._speech = 0
        self._quiet = 0
        self._active = False
        self._calibrate = int(0.45 * self.fps)  # first ~0.5 s: learn the room's background noise

    def _is_speech(self, rms: float) -> bool:
        return rms > max(self.min_level, self.noise * 3.0)

    def feed(self, frame: np.ndarray) -> "np.ndarray | None":
        """Add one frame. Returns a finished phrase (float32 mono at `sr`) or None."""
        rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        if self._calibrate > 0:
            self._calibrate -= 1
            self.noise = max(self.noise, rms) if self.noise > self.min_level else max(rms, self.min_level / 3)
            return None
        speech = self._is_speech(rms)
        if not speech:  # learn the room's noise only from quiet frames
            self.noise = 0.95 * self.noise + 0.05 * max(rms, self.min_level / 3)
        if not self._active:
            self._ring.append(frame)
            self._ring = self._ring[-self.pre:] if self.pre else []
            if speech:
                self._active, self._buf, self._speech, self._quiet = True, list(self._ring), 1, 0
            return None
        self._buf.append(frame)
        if speech:
            self._speech += 1
            self._quiet = 0
        else:
            self._quiet += 1
        if self._quiet >= self.end_frames or len(self._buf) >= self.max_frames:
            return self._finish()
        return None

    def flush(self) -> "np.ndarray | None":
        return self._finish() if self._active else None

    def _finish(self) -> "np.ndarray | None":
        buf, speech, quiet = self._buf, self._speech, self._quiet
        self._active, self._buf, self._ring, self._speech, self._quiet = False, [], [], 0, 0
        if speech < self.min_frames:  # a cough or a click, not speech
            return None
        drop = max(0, quiet - int(0.15 * self.fps))  # trailing silence only; keep 150 ms of it
        return np.concatenate(buf[:len(buf) - drop] if drop else buf).astype(np.float32)


# ---------- devices ----------

def devices() -> dict:
    """{"inputs": [names], "outputs": [names], "virtual": [likely virtual mic outputs]}"""
    import sounddevice as sd
    ins, outs = [], []
    for d in sd.query_devices():
        if d["max_input_channels"] > 0:
            ins.append(d["name"])
        if d["max_output_channels"] > 0:
            outs.append(d["name"])
    virtual = [o for o in outs if any(h in o.lower() for h in VIRTUAL_HINTS)]
    return {"inputs": ins, "outputs": outs, "virtual": virtual}


def _device_index(name: "str | None", kind: str) -> "int | None":
    if not name:
        return None
    import sounddevice as sd
    key = "max_output_channels" if kind == "output" else "max_input_channels"
    for i, d in enumerate(sd.query_devices()):
        if d[key] > 0 and d["name"] == name:
            return i
    for i, d in enumerate(sd.query_devices()):
        if d[key] > 0 and name.lower() in d["name"].lower():
            return i
    raise ValueError(f"No {kind} device called '{name}'. Run: python -m spasht.live --list-devices")


# ---------- the live session ----------

@dataclass
class Status:
    state: str = "stopped"            # stopped | starting | listening | converting | error
    phrases: int = 0
    last_text: str = ""
    last_delay: "float | None" = None  # seconds from the end of your phrase to playback starting
    voice: str = ""                   # whose voice the output uses
    error: str = ""
    history: list = field(default_factory=list)


class LiveSession:
    """Runs until stop(). `source` and `sink` can be replaced (tests feed a file and collect the output)."""

    def __init__(self, accent: str = "uk", output: "str | None" = None, input: "str | None" = None,
                 own_voice: bool = False, voice_sample: "str | None" = None, source=None, sink=None):
        self.accent, self.output, self.input = accent, output, input
        self.own_voice, self.voice_sample = own_voice, voice_sample
        self._source, self._sink = source, sink
        self.status = Status()
        self._stop = threading.Event()
        self._phrases: "queue.Queue[tuple[np.ndarray, float] | None]" = queue.Queue(maxsize=4)
        self._threads: list[threading.Thread] = []
        self._voice = None        # prepared voice for cloning
        self._gender = "Male"
        self._voice_seconds = 0.0

    # lifecycle
    def start(self) -> "LiveSession":
        from spasht import accents
        accents.get(self.accent)  # fail fast on an unknown accent
        self.status = Status(state="starting")
        self._stop.clear()
        for target in (self._listen, self._convert):
            t = threading.Thread(target=self._guard(target), daemon=True, name=f"spasht-live-{target.__name__}")
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()
        try:
            self._phrases.put_nowait(None)
        except queue.Full:
            pass
        for t in self._threads:
            t.join(timeout=5)
        self._threads = []
        if self.status.state != "error":
            self.status.state = "stopped"

    def wait(self) -> None:
        for t in self._threads:
            t.join()

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def _guard(self, fn):
        def run():
            try:
                fn()
            except Exception as e:  # surface the problem in the UI instead of dying silently
                log.exception("Live mode stopped")
                self.status.state, self.status.error = "error", _friendly(e)
                self._stop.set()
        return run

    # thread 1: microphone -> phrases
    def _listen(self) -> None:
        seg = Segmenter()
        frames = self._source if self._source is not None else self._mic_frames()
        self.status.state = "listening"
        for frame in frames:
            if self._stop.is_set():
                break
            phrase = seg.feed(frame)
            if phrase is not None:
                self._queue_phrase(phrase)
        tail = seg.flush()
        if tail is not None and not self._stop.is_set():
            self._queue_phrase(tail)
        self._phrases.put(None)  # tells the converter there is nothing more

    def _queue_phrase(self, phrase: np.ndarray) -> None:
        try:
            self._phrases.put((phrase, time.monotonic()), timeout=0.1)
        except queue.Full:  # converting is behind: drop the oldest so the meeting doesn't fall further back
            try:
                self._phrases.get_nowait()
            except queue.Empty:
                pass
            self._phrases.put((phrase, time.monotonic()))

    def _mic_frames(self):
        import sounddevice as sd
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        with sd.InputStream(samplerate=SR, blocksize=FRAME, channels=1, dtype="float32",
                            device=_device_index(self.input, "input"),
                            callback=lambda data, n, t, s: q.put(data[:, 0].copy())):
            while not self._stop.is_set():
                try:
                    yield q.get(timeout=0.2)
                except queue.Empty:
                    continue

    # thread 2: phrase -> accent -> output
    def _convert(self) -> None:
        from spasht import asr, config, tts, voice_clone, workspace
        if self.own_voice and self.voice_sample:
            self._prepare_voice(self.voice_sample)
        while True:
            item = self._phrases.get()
            if item is None or self._stop.is_set():
                break
            phrase, ended = item
            self.status.state = "converting"
            path = workspace.write_wav(phrase, SR)
            stock = out = None
            try:
                self._learn_speaker(path, phrase)
                text = asr.transcribe(path)
                if not text.strip():
                    continue
                stock = tts.synthesize(text, accent=self.accent, gender=self._gender)
                out = (voice_clone.clone(stock, self._voice, steps=config.LIVE_VC_STEPS)
                       if (self.own_voice and self._voice) else stock)
                delay = time.monotonic() - ended
                self._play(out)
                self.status.phrases += 1
                self.status.last_text, self.status.last_delay = text, delay
                self.status.history = (self.status.history + [(text, round(delay, 1))])[-5:]
            finally:
                workspace.remove(path, stock, out if out != stock else None)
                if not self._stop.is_set():
                    self.status.state = "listening"

    def _learn_speaker(self, path: str, phrase: np.ndarray) -> None:
        """Pick the closer stock voice from the first phrase; in own-voice mode, copy the voice from your
        first few seconds of speech when there is no saved sample."""
        from spasht import audio
        if self.status.voice:
            return
        try:
            clean = audio.prepare(path)
        except audio.AudioError:
            return
        self._gender = clean.stock_voice
        if not self.own_voice:
            self.status.voice = f"Stock {self._gender.lower()} voice"
            return
        if self._voice is None:
            self._voice_seconds += len(phrase) / SR
            if self._voice_seconds >= 2.5:
                self._prepare_voice(clean.voice_path)
            else:
                return
        self.status.voice = "Your voice"

    def _prepare_voice(self, sample: str) -> None:
        from spasht import voice_clone
        self._voice = voice_clone.prepare_voice(sample)
        self.status.voice = "Your voice"

    def _play(self, wav_path: str) -> None:
        import soundfile as sf
        samples, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
        if self._sink is not None:
            self._sink(samples, sr)
            return
        import sounddevice as sd
        dev = _device_index(self.output, "output")
        rate = int(sd.query_devices(dev, "output")["default_samplerate"]) if dev is not None else sr
        if rate != sr:
            import librosa
            samples = librosa.resample(samples, orig_sr=sr, target_sr=rate)
        sd.play(samples, rate, device=dev, blocking=True)


def _friendly(e: Exception) -> str:
    text = str(e)
    if "PortAudio" in text or "Error opening" in text or "Invalid device" in text:
        return ("The microphone or the virtual microphone could not be opened. Check the device names, and on "
                "macOS allow microphone access for the app that runs Spasht (System Settings > Privacy).")
    return text or type(e).__name__


# ---------- command line ----------

def main() -> None:
    p = argparse.ArgumentParser(description="Spasht live mode: re-speak your voice into a virtual microphone")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--accent", default="uk", help="a quick accent works best live: us, uk, au, ie, za, in")
    p.add_argument("--output", help="the virtual microphone, e.g. 'BlackHole 2ch' or 'CABLE Input'")
    p.add_argument("--input", help="your microphone (default: the system microphone)")
    p.add_argument("--own-voice", action="store_true", help="speak in your own voice (a few seconds slower)")
    p.add_argument("--voice-sample", help="a clip of your voice for --own-voice (default: copied as you talk)")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if a.list_devices:
        d = devices()
        print("Microphones:"); [print("  ", n) for n in d["inputs"]]
        print("Outputs:"); [print("  ", n, "  <- virtual mic" if n in d["virtual"] else "") for n in d["outputs"]]
        if not d["virtual"]:
            print("\nNo virtual microphone found. Install BlackHole (macOS), VB-Cable (Windows) or create a "
                  "PipeWire/PulseAudio null sink (Linux), then pick it as the microphone in Google Meet.")
        return
    if not a.output:
        p.error("--output is required (the virtual microphone). See --list-devices.")
    from spasht import asr
    print("Loading speech models…", flush=True)
    asr.load()
    s = LiveSession(a.accent, a.output, a.input, a.own_voice, a.voice_sample).start()
    print(f"Live: speak normally. Each phrase plays into '{a.output}' in the {a.accent} accent. Ctrl+C to stop.")
    seen = 0
    try:
        while s.running:
            time.sleep(0.3)
            if s.status.phrases > seen:
                seen = s.status.phrases
                print(f"  [{s.status.last_delay:.1f}s] {s.status.last_text}", flush=True)
        if s.status.error:
            print("Stopped:", s.status.error)
    except KeyboardInterrupt:
        pass
    finally:
        s.stop()


if __name__ == "__main__":
    main()
