"""Live mode: talk into your microphone and Spasht re-speaks each phrase in the chosen accent into a
virtual microphone, which Google Meet (or Zoom, Teams) uses as its mic.

    your mic -> phrase detector -> voice to text -> accent voice -> (your voice) -> virtual mic -> Meet

This is phrase mode, not instant: Spasht has to hear some words before it can say them in another accent.
Listening, converting and playing run at the same time, so the next phrase is converted while this one
plays. Measure the delay on your computer with `python -m eval.live_eval me.wav`.

Virtual microphone: BlackHole on macOS, VB-Cable on Windows, a PipeWire/PulseAudio null sink on Linux.
In Meet: Settings > Audio > Microphone > the virtual device.

    python -m spasht.live --list-devices
    python -m spasht.live --output "BlackHole 2ch" --accent uk
"""
import argparse
import logging
import queue
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

log = logging.getLogger("spasht.live")

SR = 16000                  # microphone sample rate used for detection and speech-to-text
FRAME = 480                 # 30 ms frames
VIRTUAL_HINTS = ("blackhole", "vb-audio", "cable input", "cable output", "cable in ", "cable out ", "virtual",
                 "loopback", "soundflower", "spasht", "null")
LOOP_HINTS = VIRTUAL_HINTS + ("stereo mix", "what u hear")  # inputs that would feed Spasht its own output

MAX_WAITING = 4             # phrases that may wait for conversion before the oldest is skipped
VOICE_FIRST, VOICE_BETTER = 2.5, 8.0  # seconds of speech for a first copy of your voice, and for a better one


# ---------- phrase detection ----------

class Segmenter:
    """Cuts a stream of 30 ms frames into phrases at natural pauses.

    Energy-based with an adaptive noise floor, so it copes with quiet rooms and fans alike.

    The longer a phrase gets, the shorter the pause that ends it: `end_silence` at first, half of that after
    3 s and a third after 4.5 s. Someone who doesn't pause is cut at the quietest moment in the last 1.5 s
    before `max_phrase`, usually between words, and the rest starts the next phrase, so nothing is lost.
    """

    def __init__(self, sr: int = SR, frame: int = FRAME, end_silence: float = 0.5, min_speech: float = 0.3,
                 max_phrase: float = 6.0, pre_roll: float = 0.3, min_level: float = 0.006):
        self.sr, self.frame = sr, frame
        self.fps = sr / frame
        self.end_frames = int(end_silence * self.fps)
        self.look_back = min(int(1.5 * self.fps), int(max_phrase * self.fps) // 2)
        self.min_frames = int(min_speech * self.fps)
        self.max_frames = int(max_phrase * self.fps)
        self.pre = int(pre_roll * self.fps)
        self.min_level = min_level
        self.noise = min_level
        self.ended_ago = 0.0     # for the last finished phrase: seconds since its final speech
        self._buf: list[np.ndarray] = []
        self._levels: list[float] = []
        self._ring: list[np.ndarray] = []
        self._speech = 0
        self._quiet = 0
        self._active = False
        self._continued = False  # this phrase is the rest of one that was cut
        self._calibrate = int(0.45 * self.fps)  # first ~0.5 s: learn the room's background noise

    def _is_speech(self, rms: float) -> bool:
        return rms > max(self.min_level, self.noise * 3.0)

    def feed(self, frame: np.ndarray) -> "np.ndarray | None":
        """Add one frame. Returns a finished phrase (float32 mono at `sr`) or None."""
        rms = float(np.sqrt(np.mean(np.square(frame)) + 1e-12))
        if self._calibrate > 0:
            self._calibrate -= 1
            level = max(self.noise, rms) if self.noise > self.min_level else max(rms, self.min_level / 3)
            self.noise = min(level, 0.02)  # if you're already talking, don't mistake your voice for noise
            return None
        speech = self._is_speech(rms)
        if not speech:  # learn the room's noise only from quiet frames
            self.noise = 0.95 * self.noise + 0.05 * max(rms, self.min_level / 3)
        if not self._active:
            self._ring.append(frame)
            self._ring = self._ring[-self.pre:] if self.pre else []
            if speech:
                self._active, self._buf, self._speech, self._quiet = True, list(self._ring), 1, 0
                self._levels = [0.0] * (len(self._buf) - 1) + [rms]
            return None
        self._buf.append(frame)
        self._levels.append(rms)
        if speech:
            self._speech += 1
            self._quiet = 0
        else:
            self._quiet += 1
        if self._quiet >= self._pause_needed():
            return self._finish()
        if len(self._buf) >= self.max_frames:
            return self._cut()
        return None

    def _pause_needed(self) -> int:
        seconds = len(self._buf) / self.fps
        return max(4, self.end_frames // (1 if seconds < 3 else 2 if seconds < 4.5 else 3))

    def _cut(self) -> "np.ndarray | None":
        """No pause yet: end the phrase at its quietest recent moment and keep the rest for the next one."""
        recent = np.convolve(self._levels[-self.look_back:], np.ones(3) / 3, mode="same")
        recent[0] = recent[-1] = np.inf  # the edges are only partly averaged
        at = len(self._buf) - self.look_back + int(len(recent) - 1 - np.argmin(recent[::-1]))  # the latest, if tied
        rest, levels, quiet = self._buf[at:], self._levels[at:], self._quiet
        self._buf, self._levels, self._quiet = self._buf[:at], self._levels[:at], 0
        phrase = self._finish()
        self.ended_ago = len(rest) / self.fps
        self._active, self._continued, self._buf, self._levels = True, True, rest, levels
        self._speech = sum(1 for level in levels if self._is_speech(level))
        self._quiet = min(quiet, len(rest))
        return phrase

    def flush(self) -> "np.ndarray | None":
        return self._finish() if self._active else None

    def _finish(self) -> "np.ndarray | None":
        buf, speech, quiet, continued = self._buf, self._speech, self._quiet, self._continued
        self._continued = False
        self._active, self._buf, self._levels, self._ring, self._speech, self._quiet = False, [], [], [], 0, 0
        self.ended_ago = quiet / self.fps
        if speech < (2 if continued else self.min_frames):  # a cough or a click, unless it's the end of a cut phrase
            return None
        drop = max(0, quiet - int(0.15 * self.fps))  # trailing silence only; keep 150 ms of it
        return np.concatenate(buf[:len(buf) - drop] if drop else buf).astype(np.float32)


# ---------- devices ----------

def _hostapi_rank(name: str) -> int:
    """Windows lists each device once per audio system. WASAPI is the modern one: full names and less delay."""
    order = ("Windows WASAPI", "Windows DirectSound", "MME")
    return order.index(name) if name in order else (99 if "WDM-KS" in name else 0)


def _listed(kind: str) -> list[tuple[int, str, str]]:
    """[(index, name, audio system)] of usable devices, best audio system first."""
    import sounddevice as sd
    key = "max_output_channels" if kind == "output" else "max_input_channels"
    apis = [a["name"] for a in sd.query_hostapis()]
    found = [(i, d["name"], apis[d["hostapi"]]) for i, d in enumerate(sd.query_devices()) if d[key] > 0]
    found = [f for f in found if _hostapi_rank(f[2]) < 99]
    best = min((_hostapi_rank(api) for _, _, api in found), default=0)
    if sys.platform == "win32":  # the same devices again under older systems, some with cut-off names
        found = [f for f in found if _hostapi_rank(f[2]) == best]
    return found


def _matches(name: str, hints: tuple[str, ...]) -> bool:
    return any(h in name.lower() for h in hints)


def devices(refresh: bool = False) -> dict:
    """{"inputs": [names], "outputs": [names], "virtual": [likely virtual mic outputs]}

    Inputs that would play Spasht's own output back to it are left out. `refresh` also finds devices
    added since Spasht started; don't use it while live mode is running, because it closes open audio.
    """
    import sounddevice as sd
    if refresh:  # the audio library only looks for devices once, when it starts
        sd._terminate()
        sd._initialize()
    ins = list(dict.fromkeys(n for _, n, _ in _listed("input") if not _matches(n, LOOP_HINTS)))
    outs = list(dict.fromkeys(n for _, n, _ in _listed("output")))
    return {"inputs": ins, "outputs": outs, "virtual": [o for o in outs if _matches(o, VIRTUAL_HINTS)]}


def _device_index(name: "str | None", kind: str) -> "int | None":
    if not name:
        return None
    listed = _listed(kind)
    for i, n, _ in listed:
        if n == name:
            return i
    for i, n, _ in listed:
        if name.lower() in n.lower():
            return i
    raise ValueError(f"No {kind} device called '{name}'. Run: python -m spasht.live --list-devices")


def _microphone(name: "str | None") -> int:
    """The microphone to use. Never one that would feed Spasht its own output, even if it's the default:
    installing VB-Cable can make the cable Windows' default microphone."""
    import sounddevice as sd
    if name:
        index = _device_index(name, "input")
        if _matches(sd.query_devices(index)["name"], LOOP_HINTS):
            raise ValueError("That microphone would play Spasht's own voice back to it. Pick your real microphone.")
        return index
    safe = [i for i, n, _ in _listed("input") if not _matches(n, LOOP_HINTS)]
    if not safe:
        raise ValueError("No microphone was found. Connect one, then press Refresh.")
    default = sd.query_hostapis(sd.query_devices(safe[0])["hostapi"])["default_input_device"]
    return default if default in safe else safe[0]


def _settings(index: int):
    """Let Windows convert the sample rate; otherwise WASAPI refuses any rate but the device's own."""
    import sounddevice as sd
    api = sd.query_hostapis(sd.query_devices(index)["hostapi"])["name"]
    return sd.WasapiSettings(auto_convert=True) if "WASAPI" in api else None


class Speaker:
    """An output device that stays open, so there's no delay reopening it for every phrase."""

    def __init__(self, name: "str | None"):
        import sounddevice as sd
        index = _device_index(name, "output")
        if index is None:
            raise ValueError("Pick the virtual microphone to send your voice to.")
        info = sd.query_devices(index)
        self.rate, self.channels = int(info["default_samplerate"]), min(2, info["max_output_channels"])
        self._stream = sd.OutputStream(samplerate=self.rate, channels=self.channels, dtype="float32", device=index,
                                       latency="low", extra_settings=_settings(index))
        self._stream.start()

    def play(self, samples: np.ndarray, sr: int, stop: "threading.Event | None" = None) -> None:
        """Play mono audio. Returns once it has been handed over, or soon after `stop` is set."""
        if sr != self.rate:
            import librosa
            samples = librosa.resample(samples, orig_sr=sr, target_sr=self.rate)
        audio = np.repeat(samples.astype(np.float32)[:, None], self.channels, axis=1)
        step = self.rate // 20
        for i in range(0, len(audio), step):
            if stop is not None and stop.is_set():
                return
            self._stream.write(np.ascontiguousarray(audio[i:i + step]))

    def close(self) -> None:
        self._stream.stop()  # plays what's left in the buffer
        self._stream.close()


def _read(path: str) -> "tuple[np.ndarray, int]":
    import soundfile as sf
    samples, sr = sf.read(path, dtype="float32", always_2d=False)
    return (samples.mean(axis=1) if samples.ndim > 1 else samples), sr


def sound_check(output: str, accent: str = "uk") -> float:
    """Speak a short sentence into `output`, to check that Google Meet can hear it. Returns its length."""
    from spasht import tts, workspace
    path = tts.synthesize("Hello! This is a Spasht sound check. If you can hear this, live mode is ready.", accent=accent)
    speaker = None
    try:
        samples, sr = _read(path)
        speaker = Speaker(output)
        speaker.play(samples, sr)
        return len(samples) / sr
    finally:
        workspace.remove(path)
        if speaker is not None:
            speaker.close()


# ---------- the live session ----------

@dataclass
class Status:
    state: str = "stopped"            # stopped | starting | listening | converting | error
    phrases: int = 0
    last_text: str = ""
    last_delay: "float | None" = None  # seconds from your last spoken sound to listeners hearing the phrase start
    skipped: int = 0                  # phrases dropped because conversion fell too far behind
    level: float = 0.0                # how loud the microphone is now (0..1)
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
        self._phrases: "queue.Queue[tuple[np.ndarray, float] | None]" = queue.Queue()
        self._ready: "queue.Queue[tuple | None]" = queue.Queue()  # converted phrases waiting to be played
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        self._busy_until = 0.0    # when everything converted so far will have finished playing
        self._voice = None        # prepared voice for cloning
        self._gender = "Male"
        self._heard: list[np.ndarray] = []  # your first few seconds of speech, until your voice is copied
        self._voice_quality = 0.0           # seconds of speech the current copy of your voice is based on

    # lifecycle
    def start(self) -> "LiveSession":
        from spasht import accents
        accents.get(self.accent)  # fail fast on an unknown accent
        self.status = Status(state="starting")
        self._stop.clear()
        for target in (self._listen, self._convert, self._playback):
            t = threading.Thread(target=self._guard(target), daemon=True, name=f"spasht-live-{target.__name__}")
            t.start()
            self._threads.append(t)
        return self

    def stop(self) -> None:
        self._stop.set()
        self._end_queues()
        for t in self._threads:
            t.join(timeout=5)
        self._threads = [t for t in self._threads if t.is_alive()]
        self._heard = []
        if self.status.state != "error":
            self.status.state = "stopped"

    def _end_queues(self) -> None:
        self._phrases.put(None)
        self._ready.put(None)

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
                self.status.state, self.status.error = "error", friendly(e)
                self._stop.set()
                self._end_queues()  # wake the other threads so they can finish
        return run

    # thread 1: microphone -> phrases
    def _listen(self) -> None:
        from spasht import config
        seg = Segmenter(max_phrase=config.LIVE_MAX_PHRASE)
        frames = self._source if self._source is not None else self._mic_frames()
        self.status.state = "listening"
        for frame in frames:
            if self._stop.is_set():
                break
            self.status.level = max(0.85 * self.status.level, min(1.0, float(np.abs(frame).max())))
            phrase = seg.feed(frame)
            if phrase is not None:
                self._phrases.put((phrase, time.monotonic() - seg.ended_ago))
        tail = seg.flush()
        if tail is not None and not self._stop.is_set():
            self._phrases.put((tail, time.monotonic() - seg.ended_ago))
        self.status.level = 0.0
        self._phrases.put(None)  # tells the converter there is nothing more

    def _mic_frames(self):
        import sounddevice as sd
        q: "queue.Queue[np.ndarray]" = queue.Queue()
        index = _microphone(self.input)
        with sd.InputStream(samplerate=SR, blocksize=FRAME, channels=1, dtype="float32", device=index,
                            latency="low", extra_settings=_settings(index),
                            callback=lambda data, n, t, s: q.put(data[:, 0].copy())):
            while not self._stop.is_set():
                try:
                    yield q.get(timeout=0.2)
                except queue.Empty:
                    continue

    # thread 2: phrase -> accent
    def _convert(self) -> None:
        from spasht import asr, config, tts, voice_clone, workspace
        if self.own_voice and self.voice_sample:
            self._prepare_voice(self.voice_sample)
            self._voice_quality = VOICE_BETTER
        try:
            while True:
                item = self._phrases.get()
                if item is None or self._stop.is_set():
                    break
                if self._phrases.qsize() > MAX_WAITING:  # too far behind for a conversation
                    self.status.skipped += 1
                    continue
                phrase, ended = item
                self.status.state = "converting"
                path = workspace.write_wav(phrase, SR)
                stock = out = None
                try:
                    self._learn_speaker(path, phrase)
                    text = asr.transcribe(path, live=True)
                    if not text.strip():
                        continue
                    stock = tts.synthesize(text, accent=self.accent, gender=self._gender, rate_wpm=self._pace())
                    out = (voice_clone.clone(stock, self._voice, steps=config.LIVE_VC_STEPS)
                           if (self.own_voice and self._voice) else stock)
                    samples, sr = _read(out)
                    with self._lock:
                        self._busy_until = max(self._busy_until, time.monotonic()) + len(samples) / sr
                    self._ready.put((samples, sr, text, ended))
                finally:
                    workspace.remove(path, stock, out if out != stock else None)
                    if not self._stop.is_set():
                        self.status.state = "listening"
                self._improve_voice()
        finally:
            self._ready.put(None)

    def _pace(self) -> int:
        """Speak a little faster while earlier phrases are still waiting to be played, to catch up."""
        with self._lock:
            behind = self._busy_until - time.monotonic()
        return int(175 * (1.25 if behind > 1.5 else 1.12 if behind > 0.5 else 1.0))

    def _learn_speaker(self, path: str, phrase: np.ndarray) -> None:
        """Pick the closer stock voice from the first phrase. In own-voice mode with no saved sample, also copy
        your voice once you've spoken for a few seconds; until then, listeners hear the stock voice."""
        from spasht import audio, workspace
        if self.own_voice and self._voice_quality < VOICE_BETTER:
            self._heard.append(phrase)
        if self.status.voice and not (self.own_voice and self._voice is None):
            return
        if not self.status.voice:
            try:
                clean = audio.prepare(path)
            except audio.AudioError:
                return
            self._gender = clean.stock_voice
            self.status.voice = f"Stock {self._gender.lower()} voice"
            workspace.remove(*(p for p in (clean.path, clean.voice_path) if p != path))
        if self.own_voice and self._voice is None and self._heard_seconds() >= VOICE_FIRST:
            self._copy_voice()

    def _improve_voice(self) -> None:
        """Once there's more of your speech to learn from, copy your voice again, between phrases."""
        if (self.own_voice and self._voice is not None and self._voice_quality < VOICE_BETTER
                and self._heard_seconds() >= VOICE_BETTER and self._phrases.empty()):
            self._copy_voice()

    def _heard_seconds(self) -> float:
        return sum(len(p) for p in self._heard) / SR

    def _copy_voice(self) -> None:
        from spasht import audio, workspace
        seconds, clean = self._heard_seconds(), None
        path = workspace.write_wav(np.concatenate(self._heard), SR)
        try:
            clean = audio.prepare(path)
            self._prepare_voice(clean.voice_path)
            self._voice_quality = seconds
            if seconds >= VOICE_BETTER:
                self._heard = []
        except audio.AudioError:
            pass  # keep listening; the next phrase may be clearer
        finally:
            workspace.remove(path, *((clean.path, clean.voice_path) if clean else ()))

    def _prepare_voice(self, sample: str) -> None:
        from spasht import voice_clone
        self._voice = voice_clone.prepare_voice(sample)
        self.status.voice = "Your voice"

    # thread 3: converted audio -> virtual microphone
    def _playback(self) -> None:
        speaker = Speaker(self.output) if self._sink is None else None
        try:
            while True:
                item = self._ready.get()
                if item is None or self._stop.is_set():
                    break
                samples, sr, text, ended = item
                delay = time.monotonic() - ended
                self.status.phrases += 1
                self.status.last_text, self.status.last_delay = text, delay
                self.status.history = (self.status.history + [(text, round(delay, 1))])[-5:]
                if speaker is not None:
                    speaker.play(samples, sr, self._stop)
                else:
                    self._sink(samples, sr)
        finally:
            if speaker is not None:
                speaker.close()


def friendly(e: Exception) -> str:
    text = str(e)
    if isinstance(e, ValueError):  # our own messages are already clear
        return text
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
        if s.status.skipped:
            print(f"Skipped {s.status.skipped} phrase(s): this computer couldn't keep up.")
        if s.status.error:
            print("Stopped:", s.status.error)
    except KeyboardInterrupt:
        pass
    finally:
        s.stop()


if __name__ == "__main__":
    main()
