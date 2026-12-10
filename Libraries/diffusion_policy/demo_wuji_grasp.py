"""
Record live teleop demonstrations of the Wuji Hand 2 "hold my hand" task (modelled on demo_real_robot.py).

Usage (RUN THIS YOURSELF: it moves the real hand):
(robodiff)$ cd ~/Libraries/diffusion_policy
(robodiff)$ python demo_wuji_grasp.py -o data/wuji_grasp/wuji_grasp_replay.zarr

Robot movement:
Open https://10.42.0.1:8443 in the Quest 3, press Start. The Wuji follows your tracked hand (--hand, default left),
through ~/metaquest/teleop.py's retargeting and safety: same gains and torque limits, targets clamped inside the
joint ranges, speed cap, holds its last pose when tracking is lost.
Your other hand is the partner: slide its fingers between the robot's, then close your tracked hand to wrap the
robot's fingers around them, hold as long as you want it to learn (the hold counter shows the time), open, take the partner hand away.

Recording control (keys are read from the whole desktop, as in demo_real_robot.py, so don't type elsewhere):
Press "C" to start an episode: first 1 s measures the quiet level (tracked hand open and still, nothing touching
          the robot), then it records.
Press "S" to stop recording (the episode is saved to disk at once).
Press "Backspace" to delete the previously recorded episode.
Press "Q" to exit program (Ctrl-C too; the hand is disabled and its settings restored).
One episode = one touch -> grasp -> hold -> release, with a second or two of open hand before and after.

Open lock (during an episode): while your tracked hand is open (finger bend under --lock_open), the robot does NOT
follow it: it stays exactly in the open pose it had when you pressed C. Following your hand's small tremor moves the
fingers, and the motors' effort from that hides a touch. Close past the threshold and it follows you again; open
fully and it locks again.
"""
import os as _os
import sys as _sys
# This file is kept in the wuji-telelop repo and linked into the lab's diffusion_policy checkout. Python searches the
# folder of the real file first, which holds only this task's files: put the lab checkout first so `diffusion_policy`
# is its full package.
DIFFUSION_POLICY_ROOT = _os.environ.get("DIFFUSION_POLICY_ROOT", _os.path.expanduser("~/Libraries/diffusion_policy"))
_sys.path.insert(0, DIFFUSION_POLICY_ROOT)
import math
import os
import signal
import sys
import time

import click
import numpy as np

METAQUEST = os.path.expanduser("~/metaquest")
WUJI_CONTROL = os.path.expanduser("~/wuji/wuji-control")
sys.path[:0] = [METAQUEST, WUJI_CONTROL]
import teleop  # noqa: E402  (~/metaquest: Quest sources, safety clamp, real-hand setup/cleanup)
from retarget import Retargeter  # noqa: E402

from diffusion_policy.common.precise_sleep import precise_wait  # noqa: E402
from diffusion_policy.common.replay_buffer import ReplayBuffer  # noqa: E402
from diffusion_policy.real_world import wuji_grasp_features as wf  # noqa: E402



class WujiHand:
    """The real hand via teleop.Real; read() averages every joint_states frame since the last call."""

    def __init__(self, sn):
        from wuji_sdk import WujiHand2
        self.index = WujiHand2.nid_to_joint_index
        self.real = teleop.Real(type("Args", (), {"sn": sn})())
        self.last = (self.real.start.copy(), np.zeros(20), np.zeros(20))

    def start_pose(self):
        return self.real.start.copy()

    def read(self):
        rows = []
        while (frame := self.real.sub.recv()) is not None:
            r = np.full((3, 20), np.nan)
            for j in frame.joints:
                i = self.index(j.nid)
                r[:, i] = j.position, j.velocity, j.effort
            rows.append(r)
        if rows:
            m = np.nanmean(np.array(rows), axis=0)
            self.last = tuple(np.where(np.isfinite(m[k]), m[k], self.last[k]) for k in range(3))
        return self.last

    def send(self, q):
        self.real.publisher.send([self.real.JointCommand(float(p), 0.0, 0.0) for p in q])

    def close(self):
        self.real.close()


class NoHand:
    """--no-hand: no hardware; positions follow the command, efforts are small noise (for testing the recorder)."""

    def __init__(self):
        self.q, self.rng = np.zeros(20), np.random.default_rng()

    def start_pose(self):
        return np.zeros(20)

    def read(self):
        return self.q.copy(), np.zeros(20), self.rng.normal(0, 3e-4, 20)

    def send(self, q):
        self.q = np.array(q)

    def close(self):
        pass


TOUCH_CUE = 15            # touch score (x quiet noise) that counts as felt: kept demos showed 20-74 before closing,
                          # the ones that closed too early 4-8

@click.command()
@click.option('--output', '-o', default='data/wuji_grasp/wuji_grasp_replay.zarr', show_default=True,
              help="Zarr replay buffer to append episodes to (created if missing).")
@click.option('--hand', type=click.Choice(['left', 'right']), default='left', show_default=True,
              help="Which of your hands drives the robot (the robot is a left hand).")
@click.option('--source', type=click.Choice(['http', 'ros']), default='http', show_default=True,
              help="Quest hand data over the page's HTTP connection, or the ROS 2 topic (open the page with ?ros).")
@click.option('--frequency', '-f', default=wf.CONTROL_HZ, type=float, show_default=True, help="Control/record Hz.")
@click.option('--smooth', default=0.15, type=float, show_default=True,
              help="Low-pass time constant on the targets, s (teleop.py uses 0.06). Higher = less of your hand's tremor "
                   "reaches the robot, so a touch stands out more in the joint efforts.")
@click.option('--lock_open', default=0.25, type=float, show_default=True,
              help="During an episode, hold the open pose still until your hand's finger bend passes this (rad); "
                   "0 = always follow.")
@click.option('--max_speed', default=2.0, type=float, show_default=True, help="Joint speed cap, rad/s.")
@click.option('--hold_seconds', default=0.0, type=float, show_default=True,
              help="Optional hold target: beep and say OPEN NOW at this many seconds (0 = no target; the policy "
                   "learns whatever hold time you demonstrate).")
@click.option('--sn', default=None, help="Connect to this hand serial number.")
@click.option('--no_hand', is_flag=True, help="No hardware (test the recorder; nothing moves).")
@click.option('--replay', default=None, help="Play a ~/metaquest/recordings/*.csv instead of the live headset.")
@click.option('--keys', default=None, hidden=True, help="Testing: scripted key presses 't:key,...' instead of the keyboard.")
def main(output, hand, source, frequency, smooth, lock_open, max_speed, hold_seconds, sn, no_hand, replay, keys):
    if frequency != wf.CONTROL_HZ:
        print(f"Note: the grip timer and policy assume {wf.CONTROL_HZ} Hz.")
    if not 0 < max_speed <= 6:
        raise click.BadParameter("--max_speed must be in (0, 6] rad/s")
    dt = 1 / frequency
    n_quiet = round(wf.QUIET_SECONDS * frequency)

    def _terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)

    os.makedirs(os.path.dirname(os.path.abspath(output)) or '.', exist_ok=True)
    replay_buffer = ReplayBuffer.create_from_path(output, mode='a')
    print(f"Saving to {output} ({replay_buffer.n_episodes} episodes already there).")

    retarget = Retargeter(handedness=hand)
    robot = NoHand() if no_hand else WujiHand(sn)
    quest, key_counter = None, None
    phase, episode, felt, locked = 'idle', None, False, False
    try:
        if replay:
            quest = teleop.ReplaySource(replay, hand)
        elif source == 'ros':
            quest = teleop.RosSource(hand)
        else:
            quest = teleop.LiveSource(hand)
        if keys:
            script = [(float(t), k) for t, k in (item.split(':') for item in keys.split(','))]
        else:
            from diffusion_policy.real_world.keystroke_counter import KeystrokeCounter
            key_counter = KeystrokeCounter()
            key_counter.start()
            script = None
        from pynput.keyboard import Key, KeyCode

        cmd = robot.start_pose()
        target = teleop.clamp(cmd)
        alpha = 1.0 - math.exp(-1.0 / (frequency * smooth))
        max_step = max_speed / frequency
        timer, quiet = wf.GripTimer(), None
        was_tracking = None
        stop = False
        print('Ready! Press "C" to start an episode, "S" to stop it, "Backspace" to delete the last one, "Q" to quit.')
        t_start = time.monotonic()
        iter_idx = 0
        while not stop:
            t_cycle_end = t_start + (iter_idx + 1) * dt
            now = iter_idx * dt

            # observe (efforts averaged since the last tick), and the grip timer from the command sent last tick
            pos, vel, eff = robot.read()
            prev_grip, grip_time = timer.time, timer.update(cmd)
            if phase == 'recording' and hold_seconds > 0 and prev_grip < hold_seconds <= grip_time:
                print(f"\a\n>>> {hold_seconds:.0f} s: OPEN NOW, then take your hand away <<<", flush=True)

            # handle key presses
            if script is not None:
                names = [k for t, k in script if now - dt < t <= now]
                press_events = [Key.backspace if k == 'backspace' else KeyCode(char=k) for k in names]
                if now > script[-1][0] + 1:
                    stop = True
            else:
                press_events = key_counter.get_press_events()
            for key_stroke in press_events:
                if key_stroke == KeyCode(char='q'):
                    stop = True
                elif key_stroke == KeyCode(char='c') and phase == 'idle' and wf.closure(cmd) > 0.6 * lock_open > 0:
                    print(f"\nOpen your hand first (finger bend {wf.closure(cmd):.2f}), then press C again.")
                elif key_stroke == KeyCode(char='c') and phase == 'idle':
                    phase, quiet = 'measuring', wf.QuietLevel()
                    open_pose, locked = cmd.copy(), lock_open > 0    # hold this pose still while the hand is open
                    print(f"\nEpisode {replay_buffer.n_episodes}: measuring the quiet level, "
                          "hold your hand open and still, don't touch the robot...")
                elif key_stroke == KeyCode(char='s') and phase != 'idle':
                    if phase == 'recording':
                        n = len(episode['action'])
                        replay_buffer.add_episode({k: np.array(v, dtype=np.float32) for k, v in episode.items()})
                        lost = int(np.sum(np.array(episode['tracking']) < 0.5))
                        print(f"\nStopped. Saved episode {replay_buffer.n_episodes - 1}: {n / frequency:.1f} s"
                              + (f"  (tracking lost for {lost / frequency:.1f} s of it)" if lost else ""))
                    else:
                        print("\nCancelled.")
                    phase, episode = 'idle', None
                elif key_stroke == Key.backspace and phase == 'idle':
                    if replay_buffer.n_episodes == 0:
                        print("\nNo episode to delete.")
                    elif script is not None or click.confirm(
                            f'\nDelete episode {replay_buffer.n_episodes - 1}?'):
                        replay_buffer.drop_episode()
                        print(f"Deleted. {replay_buffer.n_episodes} episodes.")
                    if key_counter is not None:
                        key_counter.get_press_events()      # drop the y/n typed for the prompt

            if phase == 'measuring':
                quiet.add(eff)
                if len(quiet.samples) >= n_quiet:
                    quiet.finish()
                    timer = wf.GripTimer()
                    grip_time = timer.time
                    phase = 'recording'
                    episode = {k: [] for k in ['timestamp', 'joint_pos', 'joint_vel', 'joint_effort',
                                               'effort_delta', 'touch_level', 'quiet_noise', 'grip_time', 'tracking',
                                               'action']}
                    t_episode = now
                    felt = False
                    print("Recording! Touch it, wait for 'touch felt', then grasp, hold, release.")

            # teleop command (teleop.py's loop: retarget, clamp, smooth, speed cap)
            p, age = quest.get()
            tracking = p is not None and age < teleop.STALE_SECONDS
            if tracking:
                target = teleop.clamp(retarget(p))
            if phase != 'idle' and lock_open > 0:
                bend = wf.closure(target)
                if locked and bend > lock_open:
                    locked = False                   # you're closing: follow
                elif not locked and bend < 0.6 * lock_open:
                    locked = True                    # open again: lock
                if locked:
                    target = open_pose
            if tracking != was_tracking:
                print("\ntracking your hand" if tracking else "\nno hand data: holding the last pose", flush=True)
            was_tracking = tracking
            cmd = cmd + np.clip(alpha * (target - cmd), -max_step, max_step)

            if phase == 'recording' and not felt and locked and quiet.touch_score(eff) > TOUCH_CUE:
                felt = True
                print(f"\a\n>>> touch felt: close now <<<", flush=True)
            if phase == 'recording':
                for key, val in [('timestamp', [now]), ('joint_pos', pos), ('joint_vel', vel),
                                 ('joint_effort', eff), ('effort_delta', quiet.delta(eff)),
                                 ('touch_level', quiet.touch_level(eff)), ('quiet_noise', quiet.noise),
                                 ('grip_time', [grip_time]), ('tracking', [float(tracking)]), ('action', cmd.copy())]:
                    episode[key].append(val)
            robot.send(cmd)

            if iter_idx % max(1, round(frequency / 5)) == 0:
                text = f"Episode: {replay_buffer.n_episodes}"
                if phase == 'recording':
                    held = ("  -  " if grip_time >= wf.TIMER_CAP else f"{grip_time:4.1f} s" + (
                        "" if hold_seconds <= 0 else f"/{hold_seconds:.0f} " + ("HOLD" if grip_time < hold_seconds else "OPEN")))
                    text += (f", Recording! {now - t_episode:5.1f} s | hold {held} | touch {quiet.touch_score(eff):5.0f}"
                             f" | closure {wf.closure(cmd):4.2f}" + (" | open, locked" if locked and lock_open > 0 else ""))
                elif phase == 'measuring':
                    text += ", measuring..."
                print(f"\r{text:100s}", end='', flush=True)

            precise_wait(t_cycle_end)
            iter_idx += 1
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print()
        robot.close()                       # the robot first: disable the hand and restore its settings
        if phase == 'recording' and episode and episode['action']:
            replay_buffer.add_episode({k: np.array(v, dtype=np.float32) for k, v in episode.items()})
            print(f"Saved the episode in progress ({len(episode['action']) / frequency:.1f} s).")
        if key_counter is not None:
            key_counter.stop()
        if quest is not None:
            try:
                quest.close()
            except Exception as error:
                print(f"closing the hand-data source failed: {error}", file=sys.stderr)
        print(f"{replay_buffer.n_episodes} episodes in {output}.")


if __name__ == '__main__':
    main()
