#!/usr/bin/env python3
"""Play the sim_poses routine (open, fist, open, point, pinch, open) on the real Wuji Hand 2.

Run from the SDK environment:
    cd ~/wuji/wuji-sdk-examples && source .venv/bin/activate
    python ~/wuji/wuji-control/real_poses.py --dry-run      # no hand: print what would be sent
    python ~/wuji/wuji-control/real_poses.py --slow 2       # real hand, at half speed
    python ~/wuji/wuji-control/real_poses.py                # real hand, same timing as the sim

Same control as the sim: MIT_V2 with kp=1.0, kd=0.03, the same pose targets and timing
(poses.py). Setup and cleanup follow Wuji's 7_mit_sweep.py / 8_position_mode.py examples:
disable, MIT_V2 mode, gains and effort limits set and verified, enable, ramp from the current
pose to "open" in 1 s, play the routine at 100 Hz, hold 0.5 s, disable, then restore the
original control mode, gains and effort limits. Ctrl-C stops and disables at any point.

Safety: targets are clamped to the joint ranges of Wuji's model (minus a margin); the clamped
joints are listed before anything moves. Keep the hand clear of people and objects.
"""
import argparse
import math
import signal
import sys
import time

import numpy as np
from wuji_sdk import ControlMode, JointCommand, SdkManager, WujiHand2

from poses import JOINT_COUNT, JOINT_RANGE, KD, KP, POSES, SEQUENCE, duration, reference

PUB_HZ = 100
RAMP_SECONDS = 1.0
HOLD_SECONDS = 0.5
RANGE_MARGIN = 0.05        # rad kept away from each end of the joint range
# Wuji's recommended MIT_V2 torque limits (N*m); also the firmware 3.2.0 defaults on this hand.
TORQUE_LIMITS_NM = [0.25, 0.15, 0.12, 0.08] + [0.25, 0.08, 0.08, 0.08] * 4
NAMES = ["thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip"] + [
    f"{f}_{j}" for f in ("index", "middle", "ring", "pinky") for j in ("mcp_flex", "mcp_abd", "pip", "dip")]
LO, HI = JOINT_RANGE[:, 0] + RANGE_MARGIN, JOINT_RANGE[:, 1] - RANGE_MARGIN


def clamp(q):
    return np.clip(q, LO, HI)


def report_clamps():
    lines = []
    for name, _ in SEQUENCE:
        q = np.array(POSES[name])
        for j in np.where((q < LO) | (q > HI))[0]:
            lines.append(f"  {name}: {NAMES[j]} {q[j]:+.2f} -> {clamp(q)[j]:+.2f} rad (outside joint range)")
    if lines:
        print("Targets clamped for safety:\n" + "\n".join(sorted(set(lines))))


def wait_enabled(hand):
    sub = hand.joint_diagnostics().subscribe()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            frame = None
            while (latest := sub.recv()) is not None:
                frame = latest
            if frame is not None and len(frame.joints) == JOINT_COUNT:
                if all(joint.status_word.ext_state == 2 for joint in frame.joints):
                    return
            time.sleep(0.01)
        raise TimeoutError("waiting for all joints to be enabled")
    finally:
        sub.close()


def drain_positions(sub, latest):
    """Read every queued joint_states frame; returns the newest positions (or `latest`)."""
    while (frame := sub.recv()) is not None:
        q = np.array(latest, dtype=float)
        for joint in frame.joints:
            if joint.position is not None and math.isfinite(joint.position):
                q[WujiHand2.nid_to_joint_index(joint.nid)] = joint.position
        latest = q
    return latest


def read_positions(sub):
    deadline = time.monotonic() + 5.0
    q = np.full(JOINT_COUNT, np.nan)
    while time.monotonic() < deadline:
        q = drain_positions(sub, q)
        if np.all(np.isfinite(q)):
            return q
        time.sleep(0.01)
    raise TimeoutError("waiting for positions from all 20 joints")


def verify(hand):
    limits, gains = hand.effort_limit().get(), hand.mit_params().get()
    for i, (limit, gain) in enumerate(zip(limits, gains)):
        if not (math.isclose(limit, TORQUE_LIMITS_NM[i], rel_tol=1e-4, abs_tol=1e-6)
                and math.isclose(gain.kp, KP, rel_tol=1e-4, abs_tol=1e-6)
                and math.isclose(gain.kd, KD, rel_tol=1e-4, abs_tol=1e-6)):
            raise RuntimeError(f"MIT_V2 parameter mismatch at joint {i} ({NAMES[i]})")


def play(publisher, sub, start, slow):
    """Ramp to the first pose, play the routine, hold. Returns max |command - measured| per joint."""
    first = clamp(reference(0.0)[0])
    total = duration() * slow
    ramp_steps, main_steps, hold_steps = (round(s * PUB_HZ) for s in (RAMP_SECONDS, total, HOLD_SECONDS))
    max_err, q_meas = np.zeros(JOINT_COUNT), start.copy()
    t0 = time.monotonic()
    for k in range(ramp_steps + main_steps + hold_steps + 1):
        if k <= ramp_steps:
            s = 0.5 - 0.5 * math.cos(math.pi * k / ramp_steps)
            q, qd = start + (first - start) * s, np.zeros(JOINT_COUNT)
        else:
            t = min((k - ramp_steps) / PUB_HZ, total)
            q, qd = reference(t / slow)
            q, qd = clamp(q), qd / slow
            qd[(q <= LO) | (q >= HI)] = 0.0
        publisher.send([JointCommand(float(p), float(v), 0.0) for p, v in zip(q, qd)])
        q_meas = drain_positions(sub, q_meas)
        if k > ramp_steps:
            max_err = np.maximum(max_err, np.abs(q - q_meas))
        time.sleep(max(0.0, t0 + (k + 1) / PUB_HZ - time.monotonic()))
    return max_err


def dry_run(slow):
    report_clamps()
    total = duration() * slow
    print(f"Would ramp {RAMP_SECONDS} s to 'open', play {total:.1f} s at {PUB_HZ} Hz, hold {HOLD_SECONDS} s.")
    print(f"MIT_V2 kp={KP} kd={KD}; torque limits {TORQUE_LIMITS_NM[:4]} (thumb) / {TORQUE_LIMITS_NM[4:8]} (fingers)")
    t = 0.0
    for name, seconds in SEQUENCE[1:]:
        t += seconds
        q = clamp(reference(t)[0])
        print(f"  t={t * slow:4.1f}s  {name:6s} " + " ".join(f"{x:+.2f}" for x in q))
    qd = np.array([np.abs(reference(k / 1000)[1]) for k in range(round(duration() * 1000))]).max(0) / slow
    print(f"Fastest joint speed commanded: {qd.max():.2f} rad/s ({NAMES[qd.argmax()]})")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--sn", metavar="DEVICE_SN", help="connect to this serial number")
    parser.add_argument("--slow", type=float, default=1.0, help="stretch the routine's timing (2 = half speed)")
    parser.add_argument("--dry-run", action="store_true", help="do not connect; print what would be sent")
    args = parser.parse_args()
    if args.slow < 1.0:
        parser.error("--slow must be >= 1 (the sim timing is the fastest allowed)")
    if args.dry_run:
        dry_run(args.slow)
        return 0

    report_clamps()
    manager = hand = publisher = sub = None
    original = None
    result, operation = 0, "initialize SDK"
    try:
        manager = SdkManager.instance()
        operation = "connect"
        device = (manager.connect(sn=args.sn, device_name="real_poses") if args.sn
                  else manager.auto_connect(device_name="real_poses"))
        if not isinstance(device, WujiHand2):
            raise RuntimeError(f"expected Wuji Hand 2, got {type(device).__name__}")
        hand = device
        print(f"Connected: {hand.serial_number}")
        operation = "check online joints"
        if int(hand.online_joints_count().get()) != JOINT_COUNT:
            raise RuntimeError("all 20 joints must be online")
        operation = "disable joints"
        hand.disable()
        operation = "read current control mode"
        try:
            original_mode = hand.control_mode().get()
        except Exception:
            original_mode = None            # no whole-hand mode known yet
        operation = "set MIT_V2 mode"
        hand.control_mode().set(ControlMode.MitV2)
        # Gains are stored per mode and effort limits are shared with Position mode,
        # so read what to restore *after* switching to MIT_V2.
        operation = "read current MIT_V2 gains and effort limits"
        original = (original_mode, list(hand.effort_limit().get()),
                    [(g.kp, g.kd) for g in hand.mit_params().get()])
        operation = "set MIT_V2 gains and torque limits"
        hand.mit_params().set((KP, KD))
        hand.effort_limit().set(TORQUE_LIMITS_NM)
        verify(hand)
        operation = "enable joints"
        hand.enable()
        wait_enabled(hand)
        operation = "read joint positions"
        sub = hand.joint_states().subscribe()
        start = read_positions(sub)
        publisher = hand.joint_command().publish()
        operation = "play routine"
        print(f"Playing open -> fist -> open -> point -> pinch -> open ({duration() * args.slow:.1f} s). Ctrl-C stops.")
        max_err = play(publisher, sub, start, args.slow)
        worst = np.argsort(max_err)[::-1][:3]
        print("largest tracking errors (rad):", {NAMES[i]: round(float(max_err[i]), 3) for i in worst})
    except KeyboardInterrupt:
        print("Stopped by Ctrl-C.")
    except Exception as error:
        print(f"{operation} failed: {error}", file=sys.stderr)
        result = 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for closable, what in ((publisher, "publisher"), (sub, "subscriber")):
            if closable is not None:
                try:
                    closable.close()
                except Exception as error:
                    print(f"close {what} failed: {error}", file=sys.stderr)
                    result = 1
        if hand is not None:
            try:
                hand.disable()
                if original is not None:
                    mode, limits, gains = original
                    hand.mit_params().set(gains)            # still in MIT_V2 here
                    hand.effort_limit().set(limits)
                    if mode is not None and mode != ControlMode.Off and mode != ControlMode.MitV2:
                        hand.control_mode().set(mode)
            except Exception as error:
                print(f"disable/restore failed: {error}. Check the hand's mode, gains and effort limits, "
                      "or power-cycle it, before running other programs.", file=sys.stderr)
                result = 1
        if manager is not None:
            try:
                manager.disconnect_all()
            except Exception as error:
                print(f"disconnect failed: {error}", file=sys.stderr)
                result = 1
    return result


if __name__ == "__main__":
    sys.exit(main())
