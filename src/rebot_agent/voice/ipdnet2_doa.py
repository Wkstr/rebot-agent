"""Zero-PyTorch streaming 67mm IPDnet2 ONNX DoA engine & 4-mic Delay-and-Sum beamformer.

Designed for ReSpeaker XVF3800 6-channel full-duplex capture (16 kHz, s16le):
  - CH1 (idx 0): (8, 0) XVF3800 processed beam (NS + AEC + AES + AGC) -> Silero VAD + STT
  - CH2 (idx 1): (5, 0) Aligned far-end playback reference (MUX_FAR_END_SYSDELAY)
  - CH3..CH6 (idx 2..5): (7, 0..3) 4-mic linear AEC residuals -> IPDnet2 ONNX DoA (100 ms)
    + Frequency-domain Delay-and-Sum beamformer (~0.2 ms) -> LiveKit KWS (80 ms)
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from rebot_agent.voice.respeaker_doa import ReSpeakerDoaReading

logger = logging.getLogger("rebot_agent.voice.ipdnet2_doa")

SAMPLE_RATE = 16000
SPEED_OF_SOUND = 343.0
USB_6CH_CHANNELS = 6
RAW_MIC_INDICES = (2, 3, 4, 5)  # CH3..CH6

# Default 67mm production square mic geometry (meters)
DEFAULT_67MM_MIC_POS = np.array(
    [
        [0.0335, -0.0335, 0.0],
        [0.0335, 0.0335, 0.0],
        [-0.0335, 0.0335, 0.0],
        [-0.0335, -0.0335, 0.0],
    ],
    dtype=np.float32,
)

# onnxruntime >= 1.27 on arm64 runs batch-1 convs through KleidiAI kernels that can return wrong values
_DISABLE_KLEIDIAI_KEY = "mlas.disable_kleidiai"

DEFAULT_DOA_MODEL_REL = Path("data") / "models" / "doa" / "ipdnet2_67mm_stream_int8.onnx"


def resolve_doa_model_path(
    model_path: str | Path = "",
    *,
    root_dir: Path | None = None,
) -> Path:
    """Resolve IPDnet2 streaming ONNX model path (explicit path or default data/models/doa/)."""
    base_root = root_dir or Path.cwd()
    raw = str(model_path or "").strip()
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (base_root / p)

    candidates = [
        base_root / DEFAULT_DOA_MODEL_REL,
        base_root / "data" / "models" / "doa" / "ipdnet2_stream_int8.onnx",
        base_root / "data" / "models" / "doa" / "ipdnet2_stream_fp32.onnx",
        Path(__file__).resolve().parents[3] / DEFAULT_DOA_MODEL_REL,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[0]


def map_doa_angle(raw_deg: float, *, offset_deg: float = 0.0, flip_sign: bool = False) -> float:
    deg = -float(raw_deg) if flip_sign else float(raw_deg)
    return (deg + float(offset_deg)) % 360.0


@dataclass(slots=True)
class IPDnet2DoaStep:
    raw_azi_deg: float
    adjusted_azi_deg: float
    mse: float
    speech_detected: bool
    infer_ms: float
    tracks: list[tuple[float, float]]


def _default_ort_session_factory(model_path: str, *, num_threads: int = 2) -> Any:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("未安装 onnxruntime，无法运行 IPDnet2 ONNX DoA 模型。") from exc

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    with contextlib.suppress(RuntimeError):
        opts.add_session_config_entry(_DISABLE_KLEIDIAI_KEY, "1")
    available = ort.get_available_providers()
    providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else None
    return ort.InferenceSession(model_path, sess_options=opts, providers=providers)


class IPDnet2ONNXDoaEngine:
    """Zero-PyTorch, drift-free dual-slot streaming IPDnet2 ONNX inference engine on CPU."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        meta_path: str | Path | None = None,
        mse_thresh: float | None = None,
        num_threads: int = 2,
        dual_slot: bool = True,
        half_period_frames: int = 15,
        fn_sample_len: int = 50,
        angle_offset_deg: float = 0.0,
        flip_sign: bool = False,
        session_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path is not None else self.onnx_path.parent / "stream_meta.npz"
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"未找到 IPDnet2 ONNX 模型文件: {self.onnx_path}")
        if not self.meta_path.is_file():
            raise FileNotFoundError(f"未找到 IPDnet2 元数据文件: {self.meta_path}")

        meta = np.load(self.meta_path)
        self.template_ri = meta["template_ri"].astype(np.float32)  # (360, 512, 3)
        self.azi_grid_deg = meta["azi_grid_deg"].astype(np.float32)  # (360,)
        self.mic_pos = (
            meta["mic_pos"].astype(np.float32) if "mic_pos" in meta else DEFAULT_67MM_MIC_POS.copy()
        )
        self.mse_thresh = float(mse_thresh if mse_thresh is not None else float(meta["mse_thresh"]))
        self.num_mambas = int(meta["num_mambas"])
        self.fs = int(meta["fs"])
        self.nfft = int(meta["nfft"])
        self.hop_len = int(meta["hop_len"])  # 320
        self.win_len = self.nfft             # 512
        self.overlap = self.win_len - self.hop_len  # 192
        self.frames_per_chunk = 5            # 5 * 320 = 1600 samples = 100 ms
        self.chunk_samples = self.frames_per_chunk * self.hop_len

        self.dual_slot = bool(dual_slot)
        self.half_period = max(5, int(half_period_frames))
        self.fn_sample_len = max(10, int(fn_sample_len))
        self.fn_alpha = (self.fn_sample_len - 1.0) / (self.fn_sample_len + 1.0)
        self.angle_offset_deg = float(angle_offset_deg)
        self.flip_sign = bool(flip_sign)

        n = np.arange(self.win_len, dtype=np.float32)
        self.window = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.win_len)).astype(np.float32)

        self._tpl_flat = self.template_ri.reshape(self.template_ri.shape[0], -1)  # (360, 1536)
        self._tpl_norm2 = np.sum(self._tpl_flat * self._tpl_flat, axis=-1)        # (360,)
        self._feat_dim = self._tpl_flat.shape[1]

        factory = session_factory or _default_ort_session_factory
        self.sess = factory(str(self.onnx_path), num_threads=num_threads)
        self.reset_state()

    def _new_slot(self) -> dict[str, Any]:
        return {
            "age": 0,
            "enc": np.zeros((256, 8, 4), dtype=np.float32),
            "conv": np.zeros((self.num_mambas, 16, 192, 3), dtype=np.float32),
            "ssm": np.zeros((self.num_mambas, 16, 192, 16), dtype=np.float32),
            "mu": 0.0,
            "fidx": 0,
        }

    def reset_state(self) -> None:
        self.stft_tail = np.zeros((self.overlap, 4), dtype=np.float32)
        self.slots = [self._new_slot(), self._new_slot()] if self.dual_slot else [self._new_slot()]
        self.step_cnt = 0

    def _compute_raw_stft(self, chunk_4ch: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if chunk_4ch.shape != (self.chunk_samples, 4):
            raise ValueError(f"Expected ({self.chunk_samples}, 4), got {chunk_4ch.shape}")
        buf = np.concatenate([self.stft_tail, chunk_4ch], axis=0)  # (1792, 4)
        self.stft_tail = buf[-self.overlap :].copy()

        frames = np.stack(
            [buf[t * self.hop_len : t * self.hop_len + self.win_len] for t in range(self.frames_per_chunk)],
            axis=0,
        )  # (5, 512, 4)
        frames = frames * self.window[None, :, None]
        spec = np.fft.rfft(frames, n=self.nfft, axis=1)[:, 1:, :]  # (5, 256, 4)
        spec = spec.transpose(2, 1, 0)  # (4, 256, 5)
        real = spec.real.astype(np.float32, copy=False)
        imag = spec.imag.astype(np.float32, copy=False)
        mag = np.sqrt(real * real + imag * imag)
        return real, imag, mag

    def _step_slot(
        self,
        slot: dict[str, Any],
        real: np.ndarray,
        imag: np.ndarray,
        mag: np.ndarray,
    ) -> np.ndarray:
        mu = float(slot["mu"])
        fidx = int(slot["fidx"])
        mus = np.empty((1, 1, self.frames_per_chunk), dtype=np.float32)
        for t in range(self.frames_per_chunk):
            mean_t = float(mag[:, :, t].mean())
            if fidx < self.fn_sample_len:
                mu = (mu * fidx + mean_t) / (fidx + 1)
            else:
                mu = self.fn_alpha * mu + (1.0 - self.fn_alpha) * mean_t
            mus[0, 0, t] = mu
            fidx += 1
        slot["mu"] = mu
        slot["fidx"] = fidx

        denom = mus + 1e-6
        feat = np.concatenate([real / denom, imag / denom], axis=0)[None, ...].astype(np.float32)
        pred_ipd, n_enc, n_conv, n_ssm = self.sess.run(
            None,
            {
                "stft_chunk": feat,
                "enc_state": slot["enc"],
                "conv_states": slot["conv"],
                "ssm_states": slot["ssm"],
            },
        )
        slot["enc"] = n_enc
        slot["conv"] = n_conv
        slot["ssm"] = n_ssm
        slot["age"] = int(slot["age"]) + 1
        return pred_ipd

    def _decode_doa(self, pred_ipd: np.ndarray) -> list[tuple[float, float]]:
        p = pred_ipd[0, 0]  # (512, 3, S)
        n_src = p.shape[-1]
        p_flat = p.reshape(-1, n_src).T  # (S, 1536)
        p_norm2 = np.sum(p_flat * p_flat, axis=-1, keepdims=True)  # (S, 1)
        dot = p_flat @ self._tpl_flat.T  # (S, 360)
        mse_all = (p_norm2 + self._tpl_norm2[None, :] - 2.0 * dot) / float(self._feat_dim)
        best_idx = np.argmin(mse_all, axis=-1)
        best_mse = mse_all[np.arange(n_src), best_idx]
        best_azi = self.azi_grid_deg[best_idx]
        order = np.argsort(best_mse)
        return [(float(best_azi[i]) % 360.0, float(best_mse[i])) for i in order]

    def push_and_infer(
        self,
        chunk_4ch: np.ndarray,
        *,
        angle_offset_deg: float | None = None,
        flip_sign: bool | None = None,
        mse_thresh: float | None = None,
    ) -> IPDnet2DoaStep:
        """Process 100ms (1600x4) float32 audio and return structured DoA + speech activity."""
        t0 = time.perf_counter()
        real, imag, mag = self._compute_raw_stft(chunk_4ch)

        if not self.dual_slot:
            pred = self._step_slot(self.slots[0], real, imag, mag)
        else:
            if self.step_cnt > 0 and self.step_cnt % self.half_period == 0:
                reset_idx = (self.step_cnt // self.half_period) % 2
                self.slots[reset_idx] = self._new_slot()

            p0 = self._step_slot(self.slots[0], real, imag, mag)
            p1 = self._step_slot(self.slots[1], real, imag, mag)
            pred = p0 if int(self.slots[0]["age"]) >= int(self.slots[1]["age"]) else p1

        self.step_cnt += 1
        tracks = self._decode_doa(pred)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        use_offset = self.angle_offset_deg if angle_offset_deg is None else float(angle_offset_deg)
        use_flip = self.flip_sign if flip_sign is None else bool(flip_sign)
        use_thresh = self.mse_thresh if mse_thresh is None else float(mse_thresh)

        raw_deg, best_mse = tracks[0]
        adj_deg = map_doa_angle(raw_deg, offset_deg=use_offset, flip_sign=use_flip)
        return IPDnet2DoaStep(
            raw_azi_deg=raw_deg,
            adjusted_azi_deg=adj_deg,
            mse=best_mse,
            speech_detected=(best_mse < use_thresh),
            infer_ms=infer_ms,
            tracks=tracks,
        )


class StreamingDelayAndSum:
    """Low-latency streaming 50%-overlap Hann STFT Delay-and-Sum beamformer for 4-mic array.

    Maintains constant 32ms internal buffer (nfft=512, hop=256 @ 16kHz) so any arbitrary input
    chunk length L (e.g., 480 samples = 30ms) always produces exact length L output samples.
    """

    def __init__(
        self,
        mic_pos: np.ndarray = DEFAULT_67MM_MIC_POS,
        *,
        fs: int = SAMPLE_RATE,
        nfft: int = 512,
        hop: int = 256,
        speed: float = SPEED_OF_SOUND,
    ) -> None:
        self.mic_pos = mic_pos.astype(np.float64)
        self.n_mics = self.mic_pos.shape[0]
        self.fs = fs
        self.nfft = nfft
        self.hop = hop
        self.speed = speed

        # Periodic Hann window has exact 1.0 COLA at 50% overlap (hop = nfft // 2)
        n = np.arange(nfft, dtype=np.float64)
        self.win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / nfft)).astype(np.float32)
        self._win_col = self.win[:, None]
        freqs = np.fft.rfftfreq(nfft, d=1.0 / fs)

        azi_rad = np.deg2rad(np.arange(360, dtype=np.float64))
        u_vecs = np.stack([np.cos(azi_rad), np.sin(azi_rad), np.zeros_like(azi_rad)], axis=-1)
        proj = np.einsum("gd,md->gm", u_vecs, self.mic_pos) / speed
        phase = -2.0 * np.pi * freqs[None, :, None] * proj[:, None, :]
        self.steer = (np.exp(1j * phase) / float(self.n_mics)).astype(np.complex64)
        self.reset()

    def reset(self) -> None:
        # Invariant: len(_in_buf) + len(_out_buf) == nfft (512) -> always >= L output samples ready
        self._in_buf = np.zeros((self.hop, self.n_mics), dtype=np.float32)
        self._ola_tail = np.zeros(self.hop, dtype=np.float32)
        self._out_buf = np.zeros(self.hop, dtype=np.float32)

    def process(self, raw4_f32: np.ndarray, steer_deg: float | None) -> np.ndarray:
        """Process `(L, 4)` float32 audio and return exact `(L,)` float32 beamformed mono audio."""
        n_in = len(raw4_f32)
        if n_in == 0:
            return np.zeros(0, dtype=np.float32)

        self._in_buf = np.concatenate([self._in_buf, raw4_f32.astype(np.float32, copy=False)], axis=0)
        deg_idx = int(round(float(steer_deg))) % 360 if steer_deg is not None else None
        steer_vec = self.steer[deg_idx] if deg_idx is not None else None

        produced: list[np.ndarray] = []
        while len(self._in_buf) >= self.nfft:
            frame = self._in_buf[: self.nfft] * self._win_col
            if steer_vec is None:
                y_frame = frame[:, 0]
            else:
                spec = np.fft.rfft(frame, axis=0)
                y_frame = np.fft.irfft(np.sum(spec * steer_vec, axis=1), n=self.nfft).astype(np.float32)
            produced.append(self._ola_tail + y_frame[: self.hop])
            self._ola_tail = y_frame[self.hop :].copy()
            self._in_buf = self._in_buf[self.hop :]

        if produced:
            self._out_buf = np.concatenate([self._out_buf, *produced], axis=0)

        out = self._out_buf[:n_in].copy()
        self._out_buf = self._out_buf[n_in:]
        return out


class _StreamingBiquadHPF:
    """Zero-dependency 2nd-order Butterworth high-pass filter (Direct Form II Transposed)."""

    def __init__(self, cutoff_hz: float = 120.0, *, fs: float = float(SAMPLE_RATE)) -> None:
        self.cutoff_hz = max(0.0, float(cutoff_hz))
        self.fs = float(fs)
        self._z1 = 0.0
        self._z2 = 0.0
        if self.cutoff_hz > 0.0 and self.cutoff_hz < self.fs * 0.45:
            w0 = 2.0 * math.pi * self.cutoff_hz / self.fs
            c = math.cos(w0)
            s = math.sin(w0)
            alpha = s / math.sqrt(2.0)
            a0 = 1.0 + alpha
            self._b0 = ((1.0 + c) * 0.5) / a0
            self._b1 = -(1.0 + c) / a0
            self._b2 = self._b0
            self._a1 = (-2.0 * c) / a0
            self._a2 = (1.0 - alpha) / a0
            self._enabled = True
        else:
            self._b0 = 1.0
            self._b1 = 0.0
            self._b2 = 0.0
            self._a1 = 0.0
            self._a2 = 0.0
            self._enabled = False

    def reset(self) -> None:
        self._z1 = 0.0
        self._z2 = 0.0

    def process(self, x: np.ndarray) -> np.ndarray:
        if not self._enabled or len(x) == 0:
            return x
        b0, b1, b2, a1, a2 = self._b0, self._b1, self._b2, self._a1, self._a2
        z1, z2 = self._z1, self._z2
        y = np.empty(len(x), dtype=np.float32)
        for i, xi_val in enumerate(x.tolist()):
            yi = b0 * xi_val + z1
            z1 = b1 * xi_val - a1 * yi + z2
            z2 = b2 * xi_val - a2 * yi
            y[i] = yi
        self._z1 = z1
        self._z2 = z2
        return y


@dataclass(slots=True)
class Frame6ChResult:
    speech_pcm: bytes
    kws_pcm: bytes
    ref_rms: float
    doa_step: IPDnet2DoaStep | None
    doa_reading: ReSpeakerDoaReading | None
    doa_speech_streak: int
    steer_deg: float | None
    ch1_rms: float = 0.0


class ReSpeaker6ChProcessor:
    """Unified 6-channel soft-splitter: CH3..6 -> IPDnet2 DOA + D&S -> KWS & VAD/STT (or CH1)."""

    def __init__(
        self,
        doa_engine: IPDnet2ONNXDoaEngine,
        *,
        hold_sec: float = 1.5,
        angle_offset_deg: float = 0.0,
        flip_sign: bool = False,
        mse_thresh: float | None = None,
        speech_source: str = "ds",
        speech_gain: float = 3.5,
        speech_hpf_hz: float = 120.0,
    ) -> None:
        self.doa_engine = doa_engine
        self.beamformer = StreamingDelayAndSum(mic_pos=doa_engine.mic_pos)
        self.hold_sec = max(0.1, float(hold_sec))
        self.angle_offset_deg = float(angle_offset_deg)
        self.flip_sign = bool(flip_sign)
        self.mse_thresh = mse_thresh
        src = str(speech_source or "ds").strip().lower()
        self.speech_source = "ch1" if src == "ch1" else "ds"
        self.speech_gain = max(0.5, min(12.0, float(speech_gain)))
        self.speech_hpf = _StreamingBiquadHPF(cutoff_hz=speech_hpf_hz, fs=float(SAMPLE_RATE))

        self._doa_buf = np.zeros((0, 4), dtype=np.float32)
        self._doa_speech_streak = 0
        self._recent_steps: deque[tuple[float, float, bool]] = deque(maxlen=12)
        self._last_active_raw_deg: float | None = None
        self._last_active_mono: float = 0.0
        self._smoothed_raw_deg: float | None = None
        self._smoothed_adj_deg: float | None = None
        self._smooth_alpha: float = 0.35
        self._last_step: IPDnet2DoaStep | None = None
        self._last_reading: ReSpeakerDoaReading | None = None

    @property
    def doa_speech_streak(self) -> int:
        return self._doa_speech_streak

    @property
    def last_reading(self) -> ReSpeakerDoaReading | None:
        return self._last_reading

    @property
    def last_step(self) -> IPDnet2DoaStep | None:
        return self._last_step

    def clear_barge_history(self) -> None:
        self._recent_steps.clear()
        self._doa_speech_streak = 0

    def eval_barge_cluster(
        self,
        *,
        required_frames: int = 3,
        window_frames: int | None = None,
        max_mse: float = 0.18,
        max_spread_deg: float = 35.0,
    ) -> tuple[bool, float | None, float, float]:
        """Check whether at least `required_frames` of the last `window_frames` 100ms steps form a tight
        high-confidence human speech cluster (e.g. 3-of-5 sliding window resists momentary motor spikes).

        Returns:
            (triggered, cluster_mean_deg, cluster_max_mse, cluster_spread_deg)
        """
        n_req = max(1, int(required_frames))
        win_n = n_req if window_frames is None else max(n_req, int(window_frames))
        if len(self._recent_steps) < n_req:
            return False, None, 1.0, 360.0
        window = list(self._recent_steps)[-win_n:]
        good = [(deg % 360.0, mse) for deg, mse, det in window if det and mse < float(max_mse)]
        if len(good) < n_req:
            worst_mse = max(mse for _deg, mse, _det in window)
            return False, None, worst_mse, 360.0

        # Exact circular-arc cluster search: any cluster of arc <= max_spread_deg (<180°)
        # starts at one of its members `anchor` with all members in [0, max_spread_deg] CCW.
        best_cluster: list[tuple[float, float]] | None = None
        best_key: tuple[float, float] = (1e9, 1e9)
        min_spread_seen = 360.0

        for anchor_deg, _anchor_mse in good:
            rel = sorted(
                (((deg - anchor_deg) % 360.0, deg, mse) for deg, mse in good),
                key=lambda item: item[0],
            )
            if len(rel) >= n_req:
                span_k = rel[n_req - 1][0]
                if span_k < min_spread_seen:
                    min_spread_seen = span_k
            in_arc = [(deg, mse) for off, deg, mse in rel if off <= float(max_spread_deg)]
            if len(in_arc) >= n_req:
                # Pick the n_req lowest-MSE frames inside this tight angular arc
                chosen = sorted(in_arc, key=lambda item: item[1])[:n_req]
                c_degs = [d for d, _m in chosen]
                c_spread = 0.0
                for i in range(len(c_degs)):
                    for j in range(i + 1, len(c_degs)):
                        diff = abs(((c_degs[i] - c_degs[j] + 180.0) % 360.0) - 180.0)
                        if diff > c_spread:
                            c_spread = diff
                c_max_mse = max(m for _d, m in chosen)
                key = (c_max_mse, c_spread)
                if key < best_key:
                    best_key = key
                    best_cluster = chosen

        if best_cluster is None:
            return False, None, max(m for _d, m in good), min_spread_seen

        degs = [d for d, _m in best_cluster]
        sin_m = sum(math.sin(math.radians(d)) for d in degs) / len(degs)
        cos_m = sum(math.cos(math.radians(d)) for d in degs) / len(degs)
        mean_deg = math.degrees(math.atan2(sin_m, cos_m)) % 360.0
        return True, mean_deg, best_key[0], best_key[1]

    def reset(self) -> None:
        self.doa_engine.reset_state()
        self.beamformer.reset()
        self.speech_hpf.reset()
        self._doa_buf = np.zeros((0, 4), dtype=np.float32)
        self._doa_speech_streak = 0
        self._recent_steps.clear()
        self._last_active_raw_deg = None
        self._last_active_mono = 0.0
        self._smoothed_raw_deg = None
        self._smoothed_adj_deg = None
        self._last_step = None
        self._last_reading = None

    @staticmethod
    def _circular_ema(prev_deg: float | None, new_deg: float, alpha: float) -> float:
        if prev_deg is None or alpha >= 1.0:
            return float(new_deg) % 360.0
        delta = ((float(new_deg) - float(prev_deg) + 180.0) % 360.0) - 180.0
        return (float(prev_deg) + float(alpha) * delta) % 360.0

    def process_frame(
        self,
        raw_6ch_pcm16: bytes,
        *,
        angle_offset_deg: float | None = None,
        flip_sign: bool | None = None,
        mse_thresh: float | None = None,
    ) -> Frame6ChResult:
        usable = (len(raw_6ch_pcm16) // (USB_6CH_CHANNELS * 2)) * (USB_6CH_CHANNELS * 2)
        if usable <= 0:
            return Frame6ChResult(b"", b"", 0.0, None, None, self._doa_speech_streak, None)

        arr = np.frombuffer(raw_6ch_pcm16[:usable], dtype=np.int16).reshape(-1, USB_6CH_CHANNELS)
        ch1_col = arr[:, 0].astype(np.float32)
        ch1_rms = float(np.sqrt(np.mean(ch1_col * ch1_col))) if len(ch1_col) else 0.0
        ref_col = arr[:, 1].astype(np.float32)
        ref_rms = float(np.sqrt(np.mean(ref_col * ref_col))) if len(ref_col) else 0.0

        raw4_f32 = arr[:, list(RAW_MIC_INDICES)].astype(np.float32) / 32768.0
        self._doa_buf = np.concatenate([self._doa_buf, raw4_f32], axis=0)

        use_offset = self.angle_offset_deg if angle_offset_deg is None else float(angle_offset_deg)
        use_flip = self.flip_sign if flip_sign is None else bool(flip_sign)
        use_thresh = self.mse_thresh if mse_thresh is None else float(mse_thresh)

        latest_step: IPDnet2DoaStep | None = None
        latest_reading: ReSpeakerDoaReading | None = None
        chunk_n = self.doa_engine.chunk_samples
        while len(self._doa_buf) >= chunk_n:
            chunk = self._doa_buf[:chunk_n]
            self._doa_buf = self._doa_buf[chunk_n:]
            step = self.doa_engine.push_and_infer(
                chunk,
                angle_offset_deg=use_offset,
                flip_sign=use_flip,
                mse_thresh=use_thresh,
            )
            latest_step = step
            self._last_step = step
            self._recent_steps.append((step.adjusted_azi_deg, step.mse, step.speech_detected))
            step_now = time.monotonic()
            if step.speech_detected:
                # Snap immediately on fresh utterance (>0.8s silence) or confident new speaker jump (>35°);
                # otherwise apply circular EMA smoothing to suppress ±3-5° frame jitter without wraparound jump.
                stale = self._smoothed_raw_deg is None or (step_now - self._last_active_mono) > 0.8
                raw_jump = (
                    abs(((step.raw_azi_deg - self._smoothed_raw_deg + 180.0) % 360.0) - 180.0)
                    if self._smoothed_raw_deg is not None
                    else 0.0
                )
                alpha = 1.0 if (stale or (raw_jump > 35.0 and step.mse < 0.14)) else self._smooth_alpha
                self._smoothed_raw_deg = self._circular_ema(self._smoothed_raw_deg, step.raw_azi_deg, alpha)
                self._smoothed_adj_deg = map_doa_angle(
                    self._smoothed_raw_deg, offset_deg=use_offset, flip_sign=use_flip
                )
                self._doa_speech_streak += 1
                self._last_active_raw_deg = self._smoothed_raw_deg
                self._last_active_mono = step_now
            else:
                self._doa_speech_streak = 0

            # Hold last valid smoothed speech angle during silence (just like realtime_compare --plot
            # and hardware ReSpeaker DOA_VALUE) so the UI compass never flashes random noise angles.
            eff_thresh = self.doa_engine.mse_thresh if use_thresh is None else float(use_thresh)
            disp_raw = round(self._smoothed_raw_deg) % 360 if self._smoothed_raw_deg is not None else None
            disp_adj = round(self._smoothed_adj_deg) % 360 if self._smoothed_adj_deg is not None else None
            active_tracks = [round(a, 1) for a, m in step.tracks if m < eff_thresh]
            if not active_tracks and disp_raw is not None:
                active_tracks = [float(disp_raw)]
            latest_reading = ReSpeakerDoaReading(
                available=True,
                doa_deg=disp_raw,
                adjusted_doa_deg=disp_adj,
                speech_detected=step.speech_detected,
                azimuth_deg=active_tracks,
                azimuth_rad=[round(math.radians(a), 4) for a in active_tracks],
                firmware_version=f"ipdnet2_onnx(mse={step.mse:.3f},{step.infer_ms:.1f}ms)",
                error="",
            )
            self._last_reading = latest_reading

        now_mono = time.monotonic()
        steer_deg: float | None = None
        if self._last_active_raw_deg is not None and (now_mono - self._last_active_mono) <= self.hold_sec:
            steer_deg = self._last_active_raw_deg

        kws_f32 = self.beamformer.process(raw4_f32, steer_deg)
        kws_i16 = np.round(np.clip(kws_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
        if self.speech_source == "ds":
            speech_clean = self.speech_hpf.process(kws_f32)
            speech_f32 = np.tanh(speech_clean * self.speech_gain)
            speech_i16 = np.round(np.clip(speech_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
            speech_pcm = speech_i16.tobytes()
        else:
            speech_pcm = np.ascontiguousarray(arr[:, 0]).tobytes()
        return Frame6ChResult(
            speech_pcm=speech_pcm,
            kws_pcm=kws_i16.tobytes(),
            ref_rms=ref_rms,
            doa_step=latest_step,
            doa_reading=latest_reading,
            doa_speech_streak=self._doa_speech_streak,
            steer_deg=steer_deg,
            ch1_rms=ch1_rms,
        )
