"""Replay the real-hand sweep recording in the MuJoCo sim and compare sim vs. real.

Run from ~/wuji/wuji-sim:
    pixi run -e mujoco python ~/wuji/wuji-control/diagnostics/sim_replay_sweep.py
    pixi run -e mujoco python ~/wuji/wuji-control/diagnostics/sim_replay_sweep.py path/to/recording.pkl

What it does:
  * Feeds the exact position commands that 8_position_mode_rec.py sent to the real hand
    (zero-order hold, then the same 40 Hz command low-pass the real hand was set to).
  * Uses the effort limits the real hand had during the sweep (80% of the firmware 3.2.0
    defaults) as the sim's torque limits, so "hit the limit" means the same thing in both.
  * Starts the sim at the real hand's first measured pose.
  * Records sim position, torque, and any contacts touching the thumb.
Outputs a comparison plot + a printed summary. Caveat: the real hand's internal position-mode
gains are not known; the sim uses the demo MIT gains (kp=1.0, kd=0.03), so torques are a
rough comparison, not a calibrated one.
"""
import pickle
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from wuji_sim import assets, scene
from wuji_sim.platforms import mujoco as platform
from wuji_sim.profiles import load_tau_limits

HERE = Path(__file__).resolve().parent
REC_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sweep_recording_2026-12-07.pkl"
HAND = "left"
CUTOFF_HZ = 40.0
# Effort limits on the real hand during the sweep (N*m): 0.8 x the 3.2.0 defaults from the SDK log.
REAL_DEFAULT_LIMITS = [0.25, 0.15, 0.12, 0.08] + [0.25, 0.08, 0.08, 0.08] * 4
EFFORT_SCALE = 0.8
FOCUS = 1  # thumb cmc_abd, the joint that hit its current limit on the real hand


def load_recording(path):
    rec = pickle.load(open(path, "rb"))
    t0 = rec["cmd"][0][0]
    cmd_t = np.array([t for t, _ in rec["cmd"]]) - t0
    cmd_q = np.array([q for _, q in rec["cmd"]], dtype=float)
    st_t = np.array([t for t, _ in rec["st"]]) - t0
    st_q = np.array([[j[1] for j in f] for _, f in rec["st"]], dtype=float)
    st_e = np.array([[j[3] for j in f] for _, f in rec["st"]], dtype=float)
    dg_t = np.array([t for t, _ in rec["dg"]]) - t0
    dg_cl = np.array([[bool(j[2]) for j in f] for _, f in rec["dg"]])
    return cmd_t, cmd_q, st_t, st_q, st_e, dg_t, dg_cl


def tau_limit_file(names, limits):
    lines = ['source = "real hand effort_limit during sweep (0.8 x fw 3.2.0 default)"',
             'unit = "N*m"', "", "[tau_limit]"]
    lines += [f"{n} = {v:.6g}" for n, v in zip(names, limits)]
    f = tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False)
    f.write("\n".join(lines) + "\n")
    f.close()
    return Path(f.name)


def main():
    cmd_t, cmd_q, st_t, st_q, st_e, dg_t, dg_cl = load_recording(REC_PATH)
    asset = assets.resolve(HAND, None, strict=False)

    # First load once just to get joint names, then reload with the real limits.
    names = list(platform.load(asset.mjcf, description_version=asset.expected_version).joint_names)
    limits = np.array(REAL_DEFAULT_LIMITS) * EFFORT_SCALE
    tau_file = tau_limit_file(names, limits)
    loaded = platform.load(asset.mjcf, tau_limits=load_tau_limits(tau_file),
                           description_version=asset.expected_version)
    tau_file.unlink()
    model, data = loaded.model, loaded.data
    qpos_adr, dof_adr, act = list(loaded.qpos_adr), list(loaded.dof_adr), list(loaded.actuator_ids)
    tau_limit = np.array(loaded.tau_limit)
    n = len(names)
    kp, kd = np.full(n, scene.DEMO_KP), np.full(n, scene.DEMO_KD)
    platform.set_mit_gains(loaded, kp, kd)

    # Start from the real hand's first measured pose.
    data.qpos[qpos_adr] = st_q[0]
    mujoco.mj_forward(model, data)

    dt = float(model.opt.timestep)
    t_end = st_t[-1]
    steps = int(t_end / dt)
    alpha = 1.0 - np.exp(-2 * np.pi * CUTOFF_HZ * dt)   # first-order low-pass at 40 Hz
    q_filt = st_q[0].copy()

    thumb_bodies = {b for b in range(model.nbody) if "thumb" in model.body(b).name}
    sim_t, sim_q, sim_tau, sim_cmd = [], [], [], []
    thumb_contacts = {}   # (geom_a, geom_b) -> list of times
    for step in range(steps):
        t = step * dt
        i = max(0, np.searchsorted(cmd_t, t, side="right") - 1)
        q_raw = cmd_q[i] if t >= cmd_t[0] else st_q[0]
        q_filt += alpha * (q_raw - q_filt)
        data.ctrl[act] = kp * q_filt          # position mode: velocity and feedforward targets are 0
        mujoco.mj_step(model, data)
        sim_t.append(t + dt)
        sim_q.append(data.qpos[qpos_adr].copy())
        sim_tau.append(data.actuator_force[act].copy())
        sim_cmd.append(q_filt.copy())
        for c in data.contact[:data.ncon]:
            b1, b2 = model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2]
            if b1 in thumb_bodies or b2 in thumb_bodies:
                key = tuple(sorted((model.body(b1).name, model.body(b2).name)))
                thumb_contacts.setdefault(key, []).append(t)
    sim_t, sim_q, sim_tau, sim_cmd = map(np.array, (sim_t, sim_q, sim_tau, sim_cmd))

    # ---- summary ----
    sweep = sim_t >= 1.0
    real_sweep = st_t >= 1.0
    real_cmd_at_st = cmd_q[np.clip(np.searchsorted(cmd_t, st_t, side="right") - 1, 0, None)]
    real_err = np.abs(real_cmd_at_st - st_q)[real_sweep].max(0)
    sim_err = np.abs(sim_cmd - sim_q)[sweep].max(0)
    sim_sat = (np.abs(sim_tau) >= tau_limit * 0.999)[sweep].sum(0) * dt
    real_sat = dg_cl.sum(0)

    print(f"recording: {REC_PATH.name}   sim: {steps} steps x {dt*1000:.0f} ms, kp={kp[0]}, kd={kd[0]}")
    print(f"{'joint':28s} {'limit':>6s} {'real|err|':>9s} {'sim|err|':>9s} {'real|eff|':>9s} "
          f"{'sim|tau|':>9s} {'real lim frames':>15s} {'sim sat s':>9s}")
    for j in range(n):
        mark = "  <--" if j == FOCUS else ""
        print(f"{names[j]:28s} {tau_limit[j]:6.3f} {real_err[j]:9.3f} {sim_err[j]:9.3f} "
              f"{np.abs(st_e[:, j]).max():9.3f} {np.abs(sim_tau[:, j]).max():9.3f} "
              f"{int(real_sat[j]):15d} {sim_sat[j]:9.3f}{mark}")

    print("\ncontacts touching the thumb in sim:")
    if not thumb_contacts:
        print("  none")
    for (a, b), ts in sorted(thumb_contacts.items(), key=lambda kv: -len(kv[1])):
        ts = np.array(ts)
        print(f"  {a} <-> {b}: {len(ts)*dt:.2f} s total, first {ts.min():.2f} s, last {ts.max():.2f} s")
    if dg_cl[:, FOCUS].any():
        print(f"\nreal {names[FOCUS]} hit its current limit at t = "
              f"{', '.join(f'{x:.2f}' for x in sorted(set(np.round(dg_t[dg_cl[:, FOCUS]], 2))))} s")

    # ---- plot ----
    fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
    j = FOCUS
    axes[0].plot(cmd_t, cmd_q[:, j], "k--", lw=1, label="command")
    axes[0].plot(st_t, st_q[:, j], label="real")
    axes[0].plot(sim_t, sim_q[:, j], label="sim")
    axes[0].set_ylabel("position (rad)")
    axes[0].set_title(f"{names[j]}: real vs sim replay")
    axes[1].plot(st_t, st_e[:, j], label="real effort")
    axes[1].plot(sim_t, sim_tau[:, j], label="sim actuator torque")
    for s in (1, -1):
        axes[1].axhline(s * tau_limit[j], color="r", ls=":", lw=1)
    axes[1].set_ylabel("torque (N*m)")
    for tt in dg_t[dg_cl[:, j]]:
        for ax in axes[:2]:
            ax.axvline(tt, color="r", alpha=0.15)
    axes[2].plot(st_t, real_cmd_at_st[:, j] - st_q[:, j], label="real")
    axes[2].plot(sim_t, sim_cmd[:, j] - sim_q[:, j], label="sim")
    axes[2].set_ylabel("tracking error (rad)")
    axes[2].set_xlabel("time since first command (s)   red shading = real current-limit active")
    for ax in axes:
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    out = HERE / f"sim_replay_{REC_PATH.stem}.png"
    fig.savefig(out, dpi=120)
    print("\nplot:", out)


if __name__ == "__main__":
    main()
