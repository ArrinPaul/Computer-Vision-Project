"""Microphone source for SpeechRecognition that uses `sounddevice` instead of
PyAudio. PyAudio often has no prebuilt Windows wheel for new Python versions;
`sounddevice` ships with PortAudio, so `pip install sounddevice` just works.
"""

import speech_recognition as sr


class SoundDeviceMicrophone(sr.AudioSource):
    """Drop-in replacement for sr.Microphone (same context-manager protocol)."""

    def __init__(self, sample_rate=16000, chunk_size=1024, device_index=None):
        import sounddevice as sd  # ImportError is handled by the caller

        self._sd = sd
        self.device_index = device_index
        self.SAMPLE_RATE = sample_rate
        self.CHUNK = chunk_size
        self.SAMPLE_WIDTH = 2  # 16-bit samples
        self.stream = None
        # Fail now (not on first listen) if there is no input device.
        sd.check_input_settings(device=device_index, channels=1, samplerate=sample_rate)

    class _Stream:
        def __init__(self, raw):
            self._raw = raw

        def read(self, size):
            data, _overflowed = self._raw.read(size)
            return bytes(data)

        def close(self):
            self._raw.stop()
            self._raw.close()

    def __enter__(self):
        if self.stream is not None:
            raise RuntimeError("This audio source is already inside a context manager")
        raw = self._sd.RawInputStream(
            samplerate=self.SAMPLE_RATE,
            blocksize=self.CHUNK,
            device=self.device_index,
            channels=1,
            dtype="int16",
        )
        raw.start()
        self.stream = self._Stream(raw)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self.stream is not None:
                self.stream.close()
        finally:
            self.stream = None
