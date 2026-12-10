"""Policy inputs for the Wuji "hold my hand" task, shared by the demo recorder (demo_wuji_grasp.py) and the policy
runner, so both compute them exactly the same way. numpy only.

effort_delta [20]  each joint's effort minus its quiet level (the average over QUIET_SECONDS with the hand open and
                   nothing touching it, measured at the start of every episode): the touch signal.
grip_time    [1]   seconds since the COMMANDED hand last closed (finger bend past CLOSED_RAD for COMMIT_SECONDS),
                   capped at TIMER_CAP; it keeps counting after the hand opens again. It starts at TIMER_CAP, meaning
                   "not holding, haven't held recently". It comes only from the robot's own commands, so at run time
                   it is the same signal as in the demos; it tells the policy how long it has been holding.
touch_level  [20]  per joint, log(1 + |effort_delta| / that joint's quiet noise): the touch in units of the resting
                   noise, log-compressed so a light touch (tens of noise units) and a squeeze (thousands) both register
                   after training's min/max scaling (on effort_delta's own scale a light touch is a few % of the range).
touch_score        the largest |effort_delta| in units of that joint's quiet noise (shown while recording).
"""
import numpy as np

CONTROL_HZ = 30          # demo / policy rate
QUIET_SECONDS = 1.0      # length of the quiet-level measurement at the start of an episode
CLOSED_RAD = 0.35        # rad: mean finger bend (mcp_flex + pip of index..pinky) of the command that counts as closed
                         # (first real demos: open hand ~0.0, the interlaced wrap peaks 0.65-1.1, a fist ~1.4;
                         # the raw commands are saved, so grip_time can be recomputed with another value)
COMMIT_SECONDS = 0.3     # the command must stay closed this long to count (a twitch doesn't restart the timer)
TIMER_CAP = 10.0         # s
NOISE_FLOOR = 4e-4       # N*m: smallest per-joint noise used for touch_score

FINGER_BEND = [4 + 4 * k + j for k in range(4) for j in (0, 2)]     # mcp_flex, pip of index, middle, ring, pinky


def closure(command):
    """Mean finger bend of a command [20] (rad)."""
    return float(np.mean(np.asarray(command)[FINGER_BEND]))


def touch_level(effort_delta, noise):
    return np.log1p(np.abs(effort_delta) / noise)


class QuietLevel:
    """Collects efforts while nothing touches the hand; then gives effort_delta and touch_score."""

    def __init__(self):
        self.samples = []
        self.baseline = None
        self.noise = None

    def add(self, effort):
        self.samples.append(np.asarray(effort, dtype=float))

    def finish(self):
        s = np.array(self.samples)
        self.baseline = s.mean(0)
        self.noise = np.maximum(s.std(0), NOISE_FLOOR)

    def delta(self, effort):
        return np.asarray(effort, dtype=float) - self.baseline

    def touch_level(self, effort):
        return touch_level(self.delta(effort), self.noise)

    def touch_score(self, effort):
        return float(np.max(np.abs(self.delta(effort)) / self.noise))


class GripTimer:
    def __init__(self):
        self.time = TIMER_CAP
        self.closed_ticks = 0

    def update(self, last_command):
        """Call once per tick with the command sent on the previous tick; returns grip_time (s)."""
        dt = 1.0 / CONTROL_HZ
        closed = closure(last_command) > CLOSED_RAD
        self.closed_ticks = self.closed_ticks + 1 if closed else 0
        commit = round(COMMIT_SECONDS * CONTROL_HZ)
        if self.closed_ticks == commit:
            self.time = (commit - 1) * dt        # count from when the command first crossed CLOSED_RAD
        else:
            self.time = min(self.time + dt, TIMER_CAP)
        return self.time
