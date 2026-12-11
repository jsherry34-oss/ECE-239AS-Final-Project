import numpy as np
from config import D_LAMBDA, FS, K_SAMPLES


def steering_vector(theta_deg: float, N: int, d_lambda: float = D_LAMBDA) -> np.ndarray:
    """
    ULA steering vector a_s(theta) of shape (N, 1)
    """
    theta_rad = np.deg2rad(theta_deg)
    n = np.arange(N, dtype=np.float64)[:, None]
    beta = 2.0 * np.pi * d_lambda * n * np.sin(theta_rad)
    return np.exp(-1j * beta)


def generate_lfm_pulse(
    K: int = K_SAMPLES,
    fs: float = FS,
    pulse_start: int = 40,
    pulse_len: int = 40,
    bandwidth: float = 0.4e6,
) -> np.ndarray:
    """
    generate a unit-power complex baseband LFM radar pulse
    """
    s_d = np.zeros(K, dtype=np.complex128)
    T_p = pulse_len / fs
    t = np.arange(pulse_len) / fs - (T_p / 2.0)
    chirp_rate = bandwidth / T_p
    pulse = np.exp(1j * np.pi * chirp_rate * (t ** 2))
    s_d[pulse_start : pulse_start + pulse_len] = pulse
    s_d = s_d / np.sqrt(np.mean(np.abs(s_d) ** 2))
    return s_d[None, :]


def generate_wideband_jammers(Q: int, K: int = K_SAMPLES, rng: np.random.Generator = None) -> np.ndarray:
    """
    generate Q independent unit-variance complex Gaussian wideband jamming signals
    """
    if rng is None:
        rng = np.random.default_rng()
    real = rng.standard_normal((Q, K))
    imag = rng.standard_normal((Q, K))
    return (real + 1j * imag) / np.sqrt(2.0)


def generate_awgn(N: int, K: int = K_SAMPLES, rng: np.random.Generator = None) -> np.ndarray:
    """
    generates i.i.d. unit-variance complex AWGN across N array elements and K samples
    """
    if rng is None:
        rng = np.random.default_rng()
    real = rng.standard_normal((N, K))
    imag = rng.standard_normal((N, K))
    return (real + 1j * imag) / np.sqrt(2.0)

def rrc_filter(sps: int = 4, span: int = 8, alpha: float = 0.25) -> np.ndarray:
    """
    unit energy RRC impulse response
    """
    N_taps = span * sps + 1
    t = (np.arange(N_taps) - (N_taps - 1) / 2.0) / sps  # in symbol periods
    h = np.zeros(N_taps, dtype=np.float64)

    for idx, ti in enumerate(t):
        if abs(ti) < 1e-12:
            h[idx] = 1.0 - alpha + (4.0 * alpha / np.pi)
        elif abs(abs(ti) - 1.0 / (4.0 * alpha)) < 1e-12:
            h[idx] = (alpha / np.sqrt(2.0)) * (
                (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * alpha))
                + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * alpha))
            )
        else:
            num = np.sin(np.pi * ti * (1.0 - alpha)) + 4.0 * alpha * ti * np.cos(np.pi * ti * (1.0 + alpha))
            den = np.pi * ti * (1.0 - (4.0 * alpha * ti) ** 2)
            h[idx] = num / den

    return h / np.sqrt(np.sum(h ** 2))


_RRC_TAPS = rrc_filter(sps=4, span=8, alpha=0.25)


def generate_qpsk_symbols(num_symbols: int, rng: np.random.Generator = None) -> np.ndarray:
    """
    unit energy QPSK symbols
    """
    if rng is None:
        rng = np.random.default_rng()
    re = rng.choice([-1.0, 1.0], size=num_symbols)
    im = rng.choice([-1.0, 1.0], size=num_symbols)
    return (re + 1j * im) / np.sqrt(2.0)


def generate_qpsk_waveform(
    K: int = K_SAMPLES,
    sps: int = 4,
    async_offset: bool = False,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    generate a K sample unit power RRC shaped QPSK waveform,
    if async_offset=True, apply a random sample timing offset in [0, sps-1].
    """
    if rng is None:
        rng = np.random.default_rng()

    h = _RRC_TAPS
    pad_syms = (len(h) // sps) + 4
    num_syms = int(np.ceil(K / sps)) + 2 * pad_syms
    syms = generate_qpsk_symbols(num_syms, rng=rng)

    up = np.zeros(num_syms * sps, dtype=np.complex128)
    up[::sps] = syms
    shaped = np.convolve(up, h, mode="same")

    start = pad_syms * sps + (int(rng.integers(0, sps)) if async_offset else 0)
    sig = shaped[start : start + K]
    sig = sig / (np.sqrt(np.mean(np.abs(sig) ** 2)) + 1e-12)
    return sig[None, :]


def generate_qpsk_ser_burst(
    theta_d: float,
    theta_i_list: list,
    N: int,
    snr_db: float,
    isr_db: float,
    num_symbols: int = 200,
    sps: int = 4,
    rng: np.random.Generator = None,
):
    """
    generate a full RRC shaped QPSK burst for SER evaluation.
    """
    if rng is None:
        rng = np.random.default_rng()

    h = _RRC_TAPS
    snr_lin = 10.0 ** (snr_db / 10.0)
    isr_lin = 10.0 ** (isr_db / 10.0)

    # desired QPSK signal
    tx_syms = generate_qpsk_symbols(num_symbols, rng=rng)
    up = np.zeros(num_symbols * sps, dtype=np.complex128)
    up[::sps] = tx_syms
    s_d = np.convolve(up, h, mode="full")[None, :]  # (1, K_burst)
    K_burst = s_d.shape[1]

    # scale so average symbol energy = 1
    a_d = steering_vector(theta_d, N)
    X_d = a_d @ s_d

    # asynchronous QPSK interferers scaled to match ISR relative to s_d
    p_d_sample = np.mean(np.abs(s_d) ** 2)
    Q = len(theta_i_list)
    s_i = np.vstack([
        generate_qpsk_waveform(K=K_burst, sps=sps, async_offset=True, rng=rng)
        for _ in range(Q)
    ]) * np.sqrt(isr_lin * p_d_sample)
    A_i = np.hstack([steering_vector(th, N) for th in theta_i_list])
    X_i = A_i @ s_i

    # AWGN
    sigma_n = np.sqrt(1.0 / snr_lin)
    X_n = generate_awgn(N, K=K_burst, rng=rng) * sigma_n

    return X_d + X_i + X_n, tx_syms, h, sps


def demodulate_qpsk_ser(y: np.ndarray, tx_syms: np.ndarray, h: np.ndarray, sps: int = 4):
    """
    Matched-filters beamformer output y[k], downsamples at symbol instants,
    slices by quadrant, and returns (ser, rx_syms).
    """
    mf = np.convolve(y.reshape(-1), h, mode="full")
    delay = len(h) - 1  # Combined Tx + Rx RRC group delay
    rx_syms = mf[delay : delay + len(tx_syms) * sps : sps]

    # Quadrant slicing (zero phase offset assumed)
    dec_re = np.where(np.real(rx_syms) >= 0, 1.0, -1.0)
    dec_im = np.where(np.imag(rx_syms) >= 0, 1.0, -1.0)
    dec_syms = (dec_re + 1j * dec_im) / np.sqrt(2.0)

    errors = np.sum(np.abs(dec_syms - tx_syms) > 1e-6)
    ser = errors / len(tx_syms)
    return float(ser), rx_syms


def generate_snapshot(
    theta_d: float,
    theta_i_list: list,
    N: int,
    snr_db: float,
    isr_db: float,
    K: int = K_SAMPLES,
    rng: np.random.Generator = None,
    signal_type: str = "lfm",
):
    if rng is None:
        rng = np.random.default_rng()

    Q = len(theta_i_list)
    snr_lin = 10.0 ** (snr_db / 10.0)
    isr_lin = 10.0 ** (isr_db / 10.0)

    if signal_type == "lfm":
        s_d = generate_lfm_pulse(K=K)
        s_i = generate_wideband_jammers(Q, K=K, rng=rng) * np.sqrt(isr_lin)
    elif signal_type == "qpsk":
        s_d = generate_qpsk_waveform(K=K, async_offset=False, rng=rng)
        s_i = np.vstack([
            generate_qpsk_waveform(K=K, async_offset=True, rng=rng)
            for _ in range(Q)
        ]) * np.sqrt(isr_lin)
    else:
        raise ValueError(f"Unknown signal_type: {signal_type}")

    a_d = steering_vector(theta_d, N)
    X_d = a_d @ s_d

    A_i = np.hstack([steering_vector(th, N) for th in theta_i_list])
    X_i = A_i @ s_i

    sigma_n = np.sqrt(1.0 / snr_lin)
    X_n = generate_awgn(N, K=K, rng=rng) * sigma_n

    X = X_d + X_i + X_n
    return X, X_d, X_i, X_n


def extract_autocorr_features(X: np.ndarray) -> np.ndarray:
    """
    compute sample autocorrelation matrix, extracts upper triangular
    elements, splits real/imag, and normalizes
    """
    N, K = X.shape
    R = (X @ X.conj().T) / K
    triu_idx = np.triu_indices(N)
    r_tilde = R[triu_idx]
    r_hat = np.concatenate([np.real(r_tilde), np.imag(r_tilde)])
    norm = np.linalg.norm(r_hat)
    z = r_hat / (norm + 1e-12)
    return z.astype(np.float32)