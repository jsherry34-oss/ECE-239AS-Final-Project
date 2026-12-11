import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import torch

from config import SCENARIOS, K_SAMPLES
from signals import generate_snapshot, extract_autocorr_features
from beamformers import (
    calc_nsb_weights,
    calc_mvdr_weights,
    calc_svd_mvdr_weights,
    target_to_weights,
    compute_sinr_db,
    compute_gain_pattern_db,
)
from dataset import sample_valid_angles
from models import DNN_NSB, CNN_MVDR
from scipy.special import erfc
from signals import (
    generate_snapshot,
    extract_autocorr_features,
    generate_qpsk_ser_burst,
    demodulate_qpsk_ser,
)

def predict_dnn_weights(model, X: np.ndarray, device: torch.device) -> np.ndarray:
    z = extract_autocorr_features(X)
    with torch.no_grad():
        w_hat = model(torch.from_numpy(z).unsqueeze(0).to(device)).cpu().numpy()[0]
    return target_to_weights(w_hat)

def predict_cnn_weights(cnn_model, X: np.ndarray, device: torch.device) -> np.ndarray:
    """Computes normalized 2xNxN covariance tensor and infers CNN-MVDR weights."""
    K = X.shape[1]
    R = (X @ X.conj().T) / K
    R_mat = np.stack([np.real(R), np.imag(R)], axis=0)
    R_mat = (R_mat / (np.linalg.norm(R_mat) + 1e-12)).astype(np.float32)
    with torch.no_grad():
        w_hat = cnn_model(torch.from_numpy(R_mat).unsqueeze(0).to(device)).cpu().numpy()[0]
    return target_to_weights(w_hat)

PAPER_TEST_CASES = {
    1: {"theta_d": -13.0, "theta_i": [11.0, 30.0],               "snr_db": 5.0, "isr_db": 10.0},
    2: {"theta_d":  40.0, "theta_i": [0.0, 10.0],                "snr_db": 5.0, "isr_db": 20.0},
    3: {"theta_d":  -5.0, "theta_i": [-40.0, 15.0, 25.0, 35.0],  "snr_db": 5.0, "isr_db": 10.0},
    4: {"theta_d": -25.0, "theta_i": [0.0, 20.0],                "snr_db": 5.0, "isr_db": 10.0},
    5: {"theta_d": 40.0, "theta_i": [0.0, 10.0], "snr_db": 5.0, "isr_db": 20.0},
}

def plot_sample_gain_pattern(
    model,
    scenario_id: int,
    device: torch.device,
    ckpt_dir: str = "checkpoints",
    rng: np.random.Generator = None,
    cnn_model=None
):
    cfg = SCENARIOS[scenario_id]
    tc = PAPER_TEST_CASES[scenario_id]
    theta_d, theta_i = tc["theta_d"], tc["theta_i"]
    snr_db, isr_db = tc["snr_db"], tc["isr_db"]

    X, _, _, _ = generate_snapshot(
        theta_d, theta_i, cfg.N, snr_db, isr_db, K=K_SAMPLES, rng=rng, signal_type=cfg.signal_type
    )
    w_nsb = calc_nsb_weights(theta_d, theta_i, cfg.N)
    w_dnn = predict_dnn_weights(model, X, device)

    angles = np.linspace(-90.0, 90.0, 1801)  # 0.1 deg resolution
    gain_nsb = compute_gain_pattern_db(w_nsb, angles)
    gain_dnn = compute_gain_pattern_db(w_dnn, angles)

    gain_cnn = None
    if cnn_model is not None:
        w_cnn = predict_cnn_weights(cnn_model, X, device)
        gain_cnn = compute_gain_pattern_db(w_cnn, angles)

    # print null depths and local minimum angles near each jammer
    print(f"\n--- Scenario {scenario_id} Gain Pattern Check (theta_d={theta_d}°, ISR={isr_db} dB) ---")
    for th in theta_i:
        idx = int(np.argmin(np.abs(angles - th)))
        # search +/- 2 deg window for DNN's actual null peak
        win = np.where(np.abs(angles - th) <= 2.0)[0]
        dnn_min_idx = win[np.argmin(gain_dnn[win])]
        cnn_str = ""
        if gain_cnn is not None:
            cnn_min_idx = win[np.argmin(gain_cnn[win])]
            cnn_str = f" | CNN-MVDR: {gain_cnn[idx]:6.1f} dB (min {gain_cnn[cnn_min_idx]:6.1f} dB @ {angles[cnn_min_idx]:5.1f}°)"
        print(
            f"Jammer at {th:5.1f}° | "
            f"Calc NSB: {gain_nsb[idx]:6.1f} dB | "
            f"DNN-NSB at {th:5.1f}°: {gain_dnn[idx]:6.1f} dB "
            f"(min {gain_dnn[dnn_min_idx]:6.1f} dB @ {angles[dnn_min_idx]:5.1f}°){cnn_str}"
        )

    # plot matching Figs. 7, 10, 14
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(angles, gain_nsb, "k-", linewidth=1.2, label="Calculated NSB")
    plt.plot(angles, gain_dnn, "b--", linewidth=1.3, label="DNN-NSB")
    if gain_cnn is not None:
        plt.plot(angles, gain_cnn, "g-.", linewidth=1.2, label="CNN-MVDR")

    plt.axvline(theta_d, color="gray", linestyle="--", linewidth=0.9)
    plt.text(theta_d, 3.0, f"{theta_d:g}°", ha="center", va="bottom", fontsize=9)
    for th in theta_i:
        plt.axvline(th, color="gray", linestyle=":", linewidth=0.9)
        plt.text(th, 3.0, f"{th:g}°", ha="center", va="bottom", fontsize=9)

    plt.xlim(-90, 90)
    plt.ylim(-80, 10)
    plt.xticks(np.arange(-90, 91, 30))
    plt.xlabel("Angle (deg)")
    plt.ylabel("Gain (dB)")
    plt.title(f"Scenario {scenario_id}: Gain Pattern (SNR={snr_db:g} dB, ISR={isr_db:g} dB)")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower left")
    plt.tight_layout()

    out_path = os.path.join(ckpt_dir, f"s{scenario_id}_gain_pattern.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved gain pattern to {out_path}")
    plt.show()

def qpsk_theoretical_ser(es_n0_db: np.ndarray, array_gain: int) -> np.ndarray:
    """
    QPSK SER in AWGN with ideal N-element array gain
    """
    gamma = array_gain * (10.0 ** (es_n0_db / 10.0))
    q_val = 0.5 * erfc(np.sqrt(gamma / 2.0))
    return 2.0 * q_val - (q_val ** 2)


def evaluate_qpsk_ser(
    model,
    scenario_id: int,
    device: torch.device,
    ckpt_dir: str = "checkpoints",
    num_trials: int = 1000,
    num_symbols: int = 1000,
    rng: np.random.Generator = None,
):
    cfg = SCENARIOS[scenario_id]
    if rng is None:
        rng = np.random.default_rng(456)

    # SER vs SNR (ISR = 10 dB)
    snr_grid = np.array([-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0])
    ser_snr = {k: [] for k in ["nsb", "dnn", "mvdr"]}

    for snr_db in snr_grid:
        vals = {k: [] for k in ser_snr}
        for _ in range(num_trials):
            theta_d, theta_i = sample_valid_angles(cfg, rng)
            X, tx_syms, h, sps = generate_qpsk_ser_burst(
                theta_d, theta_i, cfg.N, snr_db, 10.0, num_symbols=num_symbols, rng=rng
            )
            # Slice K_SAMPLES from the steady-state middle of the burst for covariance estimation
            mid = X.shape[1] // 2
            X_win = X[:, mid - K_SAMPLES // 2 : mid + K_SAMPLES // 2]

            w_nsb = calc_nsb_weights(theta_d, theta_i, cfg.N)
            w_dnn = predict_dnn_weights(model, X_win, device)
            w_mvdr = calc_mvdr_weights(X_win, theta_d, cfg.N)

            for key, w in [("nsb", w_nsb), ("dnn", w_dnn), ("mvdr", w_mvdr)]:
                y = w.conj().T @ X
                ser, _ = demodulate_qpsk_ser(y, tx_syms, h, sps=sps)
                vals[key].append(ser)

        for k in ser_snr:
            ser_snr[k].append(np.mean(vals[k]))

    # SER vs ISR (SNR = -2 dB)
    isr_grid = np.array([2.5, 5.0, 10.0, 15.0, 20.0])
    ser_isr = {k: [] for k in ["nsb", "dnn", "mvdr"]}

    for isr_db in isr_grid:
        vals = {k: [] for k in ser_isr}
        for _ in range(num_trials):
            theta_d, theta_i = sample_valid_angles(cfg, rng)
            X, tx_syms, h, sps = generate_qpsk_ser_burst(
                theta_d, theta_i, cfg.N, -2.0, isr_db, num_symbols=num_symbols, rng=rng
            )
            mid = X.shape[1] // 2
            X_win = X[:, mid - K_SAMPLES // 2 : mid + K_SAMPLES // 2]

            w_nsb = calc_nsb_weights(theta_d, theta_i, cfg.N)
            w_dnn = predict_dnn_weights(model, X_win, device)
            w_mvdr = calc_mvdr_weights(X_win, theta_d, cfg.N)

            for key, w in [("nsb", w_nsb), ("dnn", w_dnn), ("mvdr", w_mvdr)]:
                y = w.conj().T @ X
                ser, _ = demodulate_qpsk_ser(y, tx_syms, h, sps=sps)
                vals[key].append(ser)

        for k in ser_isr:
            ser_isr[k].append(np.mean(vals[k]))

    # plot SER curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    floor = 1e-10
    theo_ser = qpsk_theoretical_ser(snr_grid, cfg.N)
    axes[0].semilogy(snr_grid, np.maximum(theo_ser, floor), "g:", linewidth=1.5, label=f"AWGN Bound (N={cfg.N})")
    axes[0].semilogy(snr_grid, np.maximum(ser_snr["nsb"], floor), "k-s", label="Calculated NSB")
    axes[0].semilogy(snr_grid, np.maximum(ser_snr["dnn"], floor), "b--o", label="DNN-NSB")
    axes[0].semilogy(snr_grid, np.maximum(ser_snr["mvdr"], floor), "m:^", label="MVDR (Full R)")
    axes[0].set_xlabel("Per-Element SNR, $E_s/N_0$ (dB)")
    axes[0].set_ylabel("Symbol Error Rate (SER)")
    axes[0].set_title(f"Scenario {scenario_id}: QPSK SER vs SNR (ISR=10 dB)")
    axes[0].set_xlim(snr_grid[0] - 0.5, snr_grid[-1] + 0.5)
    axes[0].set_ylim(1e-9, 1.0)
    axes[0].grid(True, which="both", linestyle=":")
    axes[0].legend()

    axes[1].semilogy(isr_grid, np.maximum(ser_isr["nsb"], 1e-6), "k-s", label="Calculated NSB")
    axes[1].semilogy(isr_grid, np.maximum(ser_isr["dnn"], 1e-6), "b--o", label="DNN-NSB")
    axes[1].semilogy(isr_grid, np.maximum(ser_isr["mvdr"], 1e-6), "m:^", label="MVDR (Full R)")
    axes[1].set_xlabel("ISR (dB)")
    axes[1].set_ylabel("Symbol Error Rate (SER)")
    axes[1].set_title(f"Scenario {scenario_id}: QPSK SER vs ISR ($E_s/N_0$=-2 dB)")
    axes[1].set_ylim(1e-4, 1.0)
    axes[1].grid(True, which="both", linestyle=":")
    axes[1].legend()

    plt.tight_layout()
    ser_path = os.path.join(ckpt_dir, f"s{scenario_id}_qpsk_ser.png")
    plt.savefig(ser_path, dpi=150)
    print(f"Saved QPSK SER curves to {ser_path}")
    plt.show()

    # sample constellation comparison
    tc = PAPER_TEST_CASES[scenario_id]
    X, tx_syms, h, sps = generate_qpsk_ser_burst(
        tc["theta_d"], tc["theta_i"], cfg.N, tc["snr_db"], tc["isr_db"], num_symbols=500, rng=rng
    )
    mid = X.shape[1] // 2
    X_win = X[:, mid - K_SAMPLES // 2 : mid + K_SAMPLES // 2]

    w_nsb = calc_nsb_weights(tc["theta_d"], tc["theta_i"], cfg.N)
    w_dnn = predict_dnn_weights(model, X_win, device)

    ser_nsb, rx_nsb = demodulate_qpsk_ser(w_nsb.conj().T @ X, tx_syms, h, sps=sps)
    ser_dnn, rx_dnn = demodulate_qpsk_ser(w_dnn.conj().T @ X, tx_syms, h, sps=sps)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ideal_re = [-1/np.sqrt(2), -1/np.sqrt(2), 1/np.sqrt(2), 1/np.sqrt(2)]
    ideal_im = [-1/np.sqrt(2),  1/np.sqrt(2), -1/np.sqrt(2), 1/np.sqrt(2)]

    for ax, rx, title, ser_val in [
        (axes[0], rx_nsb, "Calculated NSB", ser_nsb),
        (axes[1], rx_dnn, "DNN-NSB", ser_dnn),
    ]:
        # normalize constellation scale for clean visual comparison
        rx_norm = rx / (np.sqrt(np.mean(np.abs(rx) ** 2)) + 1e-12)
        ax.scatter(np.real(rx_norm), np.imag(rx_norm), s=10, alpha=0.6)
        ax.scatter(ideal_re, ideal_im, c="r", marker="x", s=80, label="Ideal QPSK")
        ax.axhline(0, color="gray", lw=0.7)
        ax.axvline(0, color="gray", lw=0.7)
        ax.set_title(f"{title} (SER = {ser_val:.4f})")
        ax.set_xlabel("In-Phase (I)")
        ax.set_ylabel("Quadrature (Q)")
        ax.grid(True, linestyle=":")
        ax.legend()
        ax.axis("equal")

    plt.suptitle(
        f"Scenario {scenario_id} Constellation (DOA={tc['theta_d']}°, Jammers={tc['theta_i']}, ISR={tc['isr_db']} dB)"
    )
    plt.tight_layout()
    const_path = os.path.join(ckpt_dir, f"s{scenario_id}_qpsk_constellation.png")
    plt.savefig(const_path, dpi=150)
    print(f"Saved constellation plot to {const_path}")
    plt.show()

def evaluate_scenario(scenario_id: int, ckpt_dir: str = "checkpoints", num_trials: int = 1000):
    cfg = SCENARIOS[scenario_id]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(123)

    model = DNN_NSB(cfg.N, cfg.num_layers, cfg.hidden_nodes).to(device)
    ckpt_path = os.path.join(ckpt_dir, f"s{scenario_id}_dnn_nsb.pt")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    cnn_model = None
    cnn_ckpt = os.path.join(ckpt_dir, f"s{scenario_id}_cnn_mvdr.pt")
    if os.path.exists(cnn_ckpt):
        num_conv = 3 if scenario_id == 1 else 8
        cnn_model = CNN_MVDR(cfg.N, num_conv_layers=num_conv).to(device)
        cnn_model.load_state_dict(torch.load(cnn_ckpt, map_location=device, weights_only=True))
        cnn_model.eval()

    # SINR vs SNR sweep
    snr_grid = np.arange(0, 11, 2, dtype=np.float64)
    keys = ["nsb", "dnn", "mvdr", "svd"] + (["cnn"] if cnn_model is not None else [])
    sinr_snr = {k: [] for k in keys}
    for snr_db in snr_grid:
        vals = {k: [] for k in sinr_snr}
        for _ in range(num_trials):
            theta_d, theta_i = sample_valid_angles(cfg, rng)
            X, _, X_i, X_n = generate_snapshot(theta_d, theta_i, cfg.N, snr_db, 10.0, K=K_SAMPLES, rng=rng, signal_type=cfg.signal_type)
            w_nsb = calc_nsb_weights(theta_d, theta_i, cfg.N)
            w_dnn = predict_dnn_weights(model, X, device)
            w_mvdr = calc_mvdr_weights(X_i + X_n, theta_d, cfg.N)
            w_svd = calc_svd_mvdr_weights(X_i + X_n, theta_d, cfg.N, cfg.Q)

            vals["nsb"].append(compute_sinr_db(w_nsb, theta_d, theta_i, snr_db, 10.0))
            vals["dnn"].append(compute_sinr_db(w_dnn, theta_d, theta_i, snr_db, 10.0))
            vals["mvdr"].append(compute_sinr_db(w_mvdr, theta_d, theta_i, snr_db, 10.0))
            vals["svd"].append(compute_sinr_db(w_svd, theta_d, theta_i, snr_db, 10.0))

            if cnn_model is not None:
                w_cnn = predict_cnn_weights(cnn_model, X, device)
                vals["cnn"].append(compute_sinr_db(w_cnn, theta_d, theta_i, snr_db, 10.0))
        for k in sinr_snr:
            sinr_snr[k].append(np.mean(vals[k]))

    # SINR vs ISR sweep
    isr_grid = np.array([2.5, 5.0, 10.0, 15.0, 20.0])
    sinr_isr = {k: [] for k in keys}
    for isr_db in isr_grid:
        vals = {k: [] for k in sinr_isr}
        for _ in range(num_trials):
            theta_d, theta_i = sample_valid_angles(cfg, rng)
            X, _, X_i, X_n = generate_snapshot(theta_d, theta_i, cfg.N, 5.0, isr_db, K=K_SAMPLES, rng=rng, signal_type=cfg.signal_type)
            w_nsb = calc_nsb_weights(theta_d, theta_i, cfg.N)
            w_dnn = predict_dnn_weights(model, X, device)
            w_mvdr = calc_mvdr_weights(X_i + X_n, theta_d, cfg.N)
            w_svd = calc_svd_mvdr_weights(X_i + X_n, theta_d, cfg.N, cfg.Q)

            vals["nsb"].append(compute_sinr_db(w_nsb, theta_d, theta_i, 5.0, isr_db))
            vals["dnn"].append(compute_sinr_db(w_dnn, theta_d, theta_i, 5.0, isr_db))
            vals["mvdr"].append(compute_sinr_db(w_mvdr, theta_d, theta_i, 5.0, isr_db))
            vals["svd"].append(compute_sinr_db(w_svd, theta_d, theta_i, 5.0, isr_db))

            if cnn_model is not None:
                w_cnn = predict_cnn_weights(cnn_model, X, device)
                vals["cnn"].append(compute_sinr_db(w_cnn, theta_d, theta_i, 5.0, isr_db))
        for k in sinr_isr:
            sinr_isr[k].append(np.mean(vals[k]))

    # plot SINR curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(snr_grid, sinr_snr["nsb"], "k-", label="Calculated NSB")
    axes[0].plot(snr_grid, sinr_snr["dnn"], "b--", label="DNN-NSB")
    axes[0].plot(snr_grid, sinr_snr["mvdr"], "m:", label="MVDR")
    axes[0].plot(snr_grid, sinr_snr["svd"], "c-.", label="SVD-MVDR")
    axes[0].set_xlabel("SNR (dB)")
    axes[0].set_ylabel("SINR (dB)")
    axes[0].set_title(f"Scenario {scenario_id}: SINR vs SNR (ISR=10 dB)")
    axes[0].grid(True)
    if cnn_model is not None:
        axes[0].plot(snr_grid, sinr_snr["cnn"], "g-.", label="CNN-MVDR")
    axes[0].legend()

    axes[1].plot(isr_grid, sinr_isr["nsb"], "k-s", label="Calculated NSB")
    axes[1].plot(isr_grid, sinr_isr["dnn"], "b--o", label="DNN-NSB")
    axes[1].plot(isr_grid, sinr_isr["mvdr"], "m:^", label="MVDR")
    axes[1].plot(isr_grid, sinr_isr["svd"], "c-.v", label="SVD-MVDR")
    axes[1].set_xlabel("ISR (dB)")
    axes[1].set_ylabel("SINR (dB)")
    axes[1].set_title(f"Scenario {scenario_id}: SINR vs ISR (SNR=5 dB)")
    axes[1].grid(True)
    if cnn_model is not None:
        axes[1].plot(isr_grid, sinr_isr["cnn"], "g-.d", label="CNN-MVDR")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(ckpt_dir, f"s{scenario_id}_sinr_curves.png"), dpi=150)
    plt.show()
    plot_sample_gain_pattern(model, scenario_id, device, ckpt_dir=ckpt_dir, rng=rng, cnn_model=cnn_model)
    if cfg.signal_type == "qpsk":
        evaluate_qpsk_ser(model, scenario_id, device, ckpt_dir=ckpt_dir, num_trials=num_trials, rng=rng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--trials", type=int, default=500)
    args = parser.parse_args()
    evaluate_scenario(args.scenario, num_trials=args.trials)