"""Build the configured pipeline (engines are created once and shared)."""

import logging

from app import config
from app.pipeline.base import Pipeline

logger = logging.getLogger("deepagent.pipeline")


def _choice(name: str, value: str, allowed: tuple[str, ...]) -> str:
    if value not in allowed:
        raise ValueError(f"{name}={value!r} is not supported; choose one of {allowed}.")
    return value


def build_pipeline() -> Pipeline:
    from app.pipeline import mock, vad

    vad_cls = {"silero": vad.SileroVAD, "energy": vad.EnergyVAD}[
        _choice("VAD", config.VAD_ENGINE, ("silero", "energy"))]

    if _choice("RESPONDER", config.RESPONDER, ("deepagent", "mock")) == "deepagent":
        from app.agent.responder import DeepAgentResponder

        responder = DeepAgentResponder()
    else:
        print("Using mock responder")
        responder = mock.MockResponder()

    if _choice("STT", config.STT_ENGINE, ("faster-whisper", "mock")) == "faster-whisper":
        import ctranslate2

        from app.pipeline.stt import FasterWhisperSTT

        device = config.STT_DEVICE
        if device == "auto":
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        compute_type = config.STT_COMPUTE_TYPE
        if compute_type == "auto":
            compute_type = "float16" if device == "cuda" else "int8"
        logger.info("STT %s on %s (%s)", config.STT_MODEL, device, compute_type)
        stt = FasterWhisperSTT(config.STT_MODEL, device=device,
                               compute_type=compute_type, language=config.STT_LANGUAGE)
    else:
        stt = mock.MockSTT()

    if _choice("TTS", config.TTS_ENGINE, ("kokoro", "mock")) == "kokoro":
        import torch

        from app.pipeline.tts import KokoroTTS

        device = config.TTS_DEVICE
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("TTS kokoro on %s", device)
        tts = KokoroTTS(device=device, speed=config.TTS_SPEED)
    else:
        tts = mock.ToneTTS()

    logger.info("Pipeline: vad=%s stt=%s responder=%s tts=%s", config.VAD_ENGINE,
                config.STT_ENGINE, config.RESPONDER, config.TTS_ENGINE)
    return Pipeline(responder=responder, tts=tts, stt=stt, vad=vad_cls)
