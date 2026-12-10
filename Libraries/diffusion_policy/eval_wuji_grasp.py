"""
Run a trained "hold my hand" policy on the real Wuji Hand 2 (modelled on the README's eval_real_robot.py).

Usage (RUN THIS YOURSELF: it moves the real hand):
(robodiff)$ cd ~/Libraries/diffusion_policy
(robodiff)$ python eval_wuji_grasp.py -i data/outputs/wuji_grasp_first_19ep/checkpoints/latest.ckpt

Control (keys are read from the whole desktop, as in the recorder):
Press "C" to hand control to the policy. It first measures the quiet level (1 s: don't touch the hand), then waits.
Touch it as in your demos: it should wrap around your fingers, hold, and open.
Press "S" to take control back (the hand goes to the open pose and stays there).
Press "Q" to exit (Ctrl-C too; the hand is disabled and its settings restored).

What the policy decides, and what this program adds around it:
  * Waiting: the fingers are held still in the open pose (as in the recorder's open lock) while the policy's plan
    stays open, so a touch shows clearly in the efforts. When the plan closes past --lock_open, the policy drives.
  * After it opens again: the hand locks open, waits --settle s (take your hand away), re-measures the quiet level
    (the fingers stop slightly short of open after a grasp, which would look like a touch), then waits again.
    This is the same as starting a new episode in the recorder.
  * Safety: teleop.py's joint clamp, targets also clamped to the range seen in the demos (+ --margin), speed cap
    (--max_speed), forced release if it holds longer than --max_hold, the same gains and torque limits as teleop.
  * Optional --temporal_ensemble m: once it has closed, average the overlapping plans for each tick (smoother hold
    and release); the decisions to close, to give up closing, and to open still use the newest plan.
Each session is saved to <checkpoint run>/eval_runs/ for checking.
"""
import os as _os
import sys as _sys
# This file is kept in the wuji-telelop repo and linked into the lab's diffusion_policy checkout. Python searches the
# folder of the real file first, which holds only this task's files: put the lab checkout first so `diffusion_policy`
# is its full package.
DIFFUSION_POLICY_ROOT = _os.environ.get("DIFFUSION_POLICY_ROOT", _os.path.expanduser("~/Libraries/diffusion_policy"))
_sys.path.insert(0, DIFFUSION_POLICY_ROOT)
import os
import signal
import threading
import time

import click
import dill
import hydra
import numpy as np
import torch
from diffusers import DDIMScheduler
from omegaconf import OmegaConf

import demo_wuji_grasp as demo   # the recorder: WujiHand (real hand I/O), teleop safety clamp
from diffusion_policy.common.precise_sleep import precise_wait
from diffusion_policy.common.replay_buffer import ReplayBuffer
from diffusion_policy.real_world import wuji_grasp_features as wf

OmegaConf.register_new_resolver("eval", eval, replace=True)


def load_policy(ckpt, inference_steps):
    payload = torch.load(open(ckpt, 'rb'), pickle_module=dill, weights_only=False)
    cfg = payload['cfg']
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=os.path.dirname(os.path.dirname(ckpt)))
    workspace.load_payload(payload, exclude_keys=None, include_keys=None)
    policy = workspace.ema_model if cfg.training.use_ema else workspace.model
    policy.eval().to('cuda')
    if inference_steps > 0:
        # same trained model, faster sampler: DDIM 16 steps ~90 ms vs DDPM 100 steps ~570 ms, same replay accuracy
        policy.noise_scheduler = DDIMScheduler.from_config(policy.noise_scheduler.config)
        policy.num_inference_steps = inference_steps
    return cfg, policy


class Planner(threading.Thread):
    """Runs the policy in the background so the 30 Hz loop never waits for the GPU."""

    def __init__(self, policy, n_obs_steps, samples):
        super().__init__(daemon=True)
        self.policy, self.To, self.samples = policy, n_obs_steps, samples
        self.request, self.result = None, None
        self.cv = threading.Condition()
        self.stopped = False

    def ask(self, obs_window, tick):
        with self.cv:
            self.request = (obs_window.copy(), tick)
            self.cv.notify()

    def busy(self):
        with self.cv:
            return self.request is not None

    def take(self):
        with self.cv:
            r, self.result = self.result, None
            return r

    def run(self):
        while True:
            with self.cv:
                while self.request is None and not self.stopped:
                    self.cv.wait()
                if self.stopped:
                    return
                window, tick = self.request
            t0 = time.monotonic()
            obs = torch.from_numpy(np.repeat(window[None], self.samples, 0).astype(np.float32)).cuda()
            with torch.no_grad():
                plans = self.policy.predict_action({'obs': obs})['action_pred'].cpu().numpy()   # samples, horizon, 20
            # median over samples outvotes the odd bad sample; action_pred[To-1+k] is the action k ticks after `tick`
            plan = np.median(plans, axis=0)[self.To - 1:]
            with self.cv:
                self.result = (plan, tick, (time.monotonic() - t0) * 1000)
                self.request = None

    def stop(self):
        with self.cv:
            self.stopped = True
            self.cv.notify()


class ReplayHand:
    """--test_episode N: no hardware. Efforts replay a recorded episode (open loop: the fingers moving doesn't
    change them), positions follow the command. Checks the program reacts to a touch, holds and opens."""

    def __init__(self, zarr_path, episode):
        rb = ReplayBuffer.create_from_path(zarr_path)
        ends = np.r_[0, rb.episode_ends[:]]
        self.eff = rb['joint_effort'][ends[episode]:ends[episode + 1]]
        self.k, self.q, self.playing = 0, np.zeros(20), False

    def begin(self):
        self.playing = True                 # start the episode's efforts when control goes to the policy

    def start_pose(self):
        return np.zeros(20)

    def read(self):
        e = self.eff[min(self.k, len(self.eff) - 1)]
        self.k += self.playing
        return self.q.copy(), np.zeros(20), e

    def send(self, q):
        self.q = np.array(q)

    def close(self):
        pass


@click.command()
@click.option('--input', '-i', 'ckpt', required=True, help='Checkpoint (.ckpt) to run.')
@click.option('--dataset', default='data/wuji_grasp/wuji_grasp_replay.zarr', show_default=True,
              help='The demos: the open pose and the safe joint range are taken from them.')
@click.option('--steps_per_inference', '-si', default=8, type=int, show_default=True,
              help='Re-plan after executing this many steps of each plan.')
@click.option('--inference_steps', default=16, type=int, show_default=True,
              help='DDIM denoising steps (0 = the checkpoint\'s own DDPM sampler, too slow for 30 Hz).')
@click.option('--samples', default=8, type=int, show_default=True, help='Plans sampled per inference (median).')
@click.option('--lock_open', default=0.25, type=float, show_default=True,
              help='Hold the open pose still until the plan\'s finger bend passes this (rad).')
@click.option('--settle', default=2.0, type=float, show_default=True,
              help='After it opens: seconds to wait (take your hand away) before re-measuring the quiet level.')
@click.option('--max_hold', default=8.0, type=float, show_default=True, help='Forced release after this many s closed.')
@click.option('--max_speed', default=2.0, type=float, show_default=True, help='Joint speed cap, rad/s.')
@click.option('--margin', default=0.1, type=float, show_default=True, help='Allowed beyond the demos\' joint range, rad.')
@click.option('--temporal_ensemble', default=0.0, type=float, show_default=True,
              help='ACT-style temporal ensembling once the policy has closed, with weight decay m (e.g. 0.1; '
                   '0 = off: execute the newest plan). The close / release decisions always use the newest plan.')
@click.option('--sn', default=None, help='Connect to this hand serial number.')
@click.option('--test_episode', default=None, type=int, help='No hardware: replay this demo episode\'s efforts.')
@click.option('--keys', default=None, hidden=True, help="Testing: scripted key presses 't:key,...'.")
def main(ckpt, dataset, steps_per_inference, inference_steps, samples, lock_open, settle, max_hold, max_speed,
         margin, temporal_ensemble, sn, test_episode, keys):
    cfg, policy = load_policy(ckpt, inference_steps)
    obs_keys, To = list(cfg.task.obs_keys), cfg.n_obs_steps
    if not set(obs_keys) <= {'effort_delta', 'touch_level', 'grip_time'}:
        raise click.ClickException(f"this runner computes effort_delta, touch_level, grip_time; the checkpoint uses {obs_keys}")
    dt = 1.0 / wf.CONTROL_HZ
    n_quiet = round(wf.QUIET_SECONDS * wf.CONTROL_HZ)

    # open pose and safe range from the demos
    rb = ReplayBuffer.create_from_path(dataset)
    actions = rb['action'][:]
    starts = np.r_[0, rb.episode_ends[:-1]]
    open_pose = np.median(actions[starts], axis=0)
    lo = np.maximum(actions.min(0) - margin, demo.teleop.LO)
    hi = np.minimum(actions.max(0) + margin, demo.teleop.HI)
    print(f"Open pose: median of {len(starts)} demo starts (finger bend {wf.closure(open_pose):.2f}). "
          f"Joint range: demos +- {margin} rad.")

    out_dir = os.path.join(os.path.dirname(os.path.dirname(ckpt)), 'eval_runs')
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, time.strftime('run_%Y%m%d_%H%M%S.npz'))
    log = {k: [] for k in ['t', 'state', 'joint_pos', 'joint_effort', 'effort_delta', 'touch_level', 'grip_time', 'command',
                           'plan_closure', 'infer_ms', 'n_ensembled']}

    def _terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _terminate)

    planner = Planner(policy, To, samples)
    planner.start()
    # warm up the GPU before touching the hardware
    planner.ask(np.zeros((To, cfg.task.obs_dim), np.float32), 0)
    while planner.busy():
        time.sleep(0.01)
    planner.take()

    robot = ReplayHand(dataset, test_episode) if test_episode is not None else demo.WujiHand(sn)
    key_counter = None
    try:
        if keys:
            script = [(float(t), k) for t, k in (item.split(':') for item in keys.split(','))]
        else:
            from diffusion_policy.real_world.keystroke_counter import KeystrokeCounter
            key_counter = KeystrokeCounter()
            key_counter.start()
            script = None
        from pynput.keyboard import KeyCode

        # ease to the open pose first (speed-capped), then wait for "C"
        cmd = robot.start_pose()
        state, state_t = 'human', 0.0      # human -> measuring -> waiting -> policy -> settling -> measuring ...
        quiet, timer = None, wf.GripTimer()
        history, plan, plan_tick, closed_since, recent, n_ens = [], None, 0, None, [], 1
        infer_ms = np.nan
        max_step = max_speed * dt
        print('Ready! Press "C" to hand control to the policy, "S" to take it back, "Q" to quit.')
        t_start = time.monotonic()
        k, stop = 0, False
        while not stop:
            t_cycle_end = t_start + (k + 1) * dt
            now = k * dt
            pos, vel, eff = robot.read()
            grip_time = timer.update(cmd)

            if script is not None:
                press_events = [KeyCode(char=c) for t, c in script if now - dt < t <= now]
                stop = now > script[-1][0] + 1
            else:
                press_events = key_counter.get_press_events()
            for key_stroke in press_events:
                if key_stroke == KeyCode(char='q'):
                    stop = True
                elif key_stroke == KeyCode(char='c') and state == 'human':
                    state, state_t, quiet = 'measuring', now, wf.QuietLevel()
                    print("\nPolicy in control. Measuring the quiet level: don't touch the hand...")
                    if hasattr(robot, 'begin'):
                        robot.begin()
                elif key_stroke == KeyCode(char='s') and state != 'human':
                    state, state_t = 'human', now
                    print("\nStopped: back to the open pose.")

            # observations (the same features as the recorder)
            if state == 'measuring':
                quiet.add(eff)
                if len(quiet.samples) >= n_quiet:
                    quiet.finish()
                    timer, history, plan = wf.GripTimer(), [], None
                    grip_time = timer.time
                    state, state_t = 'waiting', now
                    print("Waiting for a touch.")
            have_quiet = quiet is not None and quiet.baseline is not None
            delta = quiet.delta(eff) if have_quiet else np.zeros(20)
            features = {'effort_delta': delta, 'grip_time': [grip_time],
                        'touch_level': quiet.touch_level(eff) if have_quiet else np.zeros(20)}
            if state in ('waiting', 'policy'):
                history = (history + [np.concatenate([features[key] for key in obs_keys])])[-To:]
                while len(history) < To:
                    history.insert(0, history[0])

            # new plan?
            res = planner.take()
            if res is not None and state in ('waiting', 'policy'):
                plan, plan_tick, infer_ms = res
                if state == 'policy':
                    recent.append((plan, plan_tick))
            # with temporal ensembling, once committed re-plan as often as inference allows (~every 3 ticks)
            every = 1 if (temporal_ensemble and closed_since is not None) else steps_per_inference
            if state in ('waiting', 'policy') and not planner.busy() and (
                    plan is None or k - plan_tick >= every - round(infer_ms / 1000 / dt + 0.5)):
                planner.ask(np.array(history, np.float32), k)

            # target
            target = open_pose
            planned = None
            if plan is not None and state in ('waiting', 'policy'):
                planned = plan[min(max(k - plan_tick, 0), len(plan) - 1)]
            if state == 'waiting' and planned is not None and wf.closure(planned) > lock_open:
                state, state_t, closed_since = 'policy', now, None
                recent = [(plan, plan_tick)]             # ensemble only plans made since it decided to close
                print(f"\n[{now:6.1f} s] policy is closing")
            if state == 'policy':
                target = planned
                n_ens = 1
                if temporal_ensemble and closed_since is not None:
                    # ACT-style temporal ensembling, only after committing (the close/stay-open and release
                    # decisions above and below still use the newest plan): average every recent plan's action
                    # for this tick, weights exp(-m * i) with i = 0 the oldest
                    recent = [(p, t0) for p, t0 in recent if k - t0 < len(p)]
                    acts = [p[k - t0] for p, t0 in recent if k - t0 >= 0]
                    if acts:
                        w = np.exp(-temporal_ensemble * np.arange(len(acts)))
                        target = np.average(acts, axis=0, weights=w)
                        n_ens = len(acts)
                if closed_since is None and wf.closure(planned) < 0.6 * lock_open:
                    state = 'waiting'                    # changed its mind before closing: lock open again
                    print(f"\n[{now:6.1f} s] policy stayed open")
                elif wf.closure(cmd) > wf.CLOSED_RAD and closed_since is None:
                    closed_since = now
                if closed_since is not None and now - closed_since > max_hold:
                    state, state_t = 'settling', now
                    print(f"\n[{now:6.1f} s] SAFETY: held longer than {max_hold:.0f} s, opening")
                elif closed_since is not None and wf.closure(planned) < 0.6 * lock_open:
                    state, state_t = 'settling', now
                    print(f"\n[{now:6.1f} s] policy opened (held {now - closed_since:.1f} s). Take your hand away.")
            if state == 'settling' and now - state_t >= settle:
                state, state_t, quiet = 'measuring', now, wf.QuietLevel()

            target = np.clip(demo.teleop.clamp(target), lo, hi)
            cmd = cmd + np.clip(target - cmd, -max_step, max_step)
            robot.send(cmd)

            for key, val in [('t', now), ('state', state), ('joint_pos', pos), ('joint_effort', eff),
                             ('effort_delta', delta), ('touch_level', features['touch_level']), ('grip_time', grip_time), ('command', cmd.copy()),
                             ('plan_closure', wf.closure(planned) if planned is not None else np.nan),
                             ('infer_ms', infer_ms), ('n_ensembled', n_ens if state == 'policy' else 0)]:
                log[key].append(val)
            if k % 6 == 0:
                touch = quiet.touch_score(eff) if (quiet is not None and quiet.baseline is not None) else 0
                print(f"\r{state:9s} | touch {touch:5.0f} | hold {grip_time if grip_time < wf.TIMER_CAP else 0:4.1f} s"
                      f" | finger bend {wf.closure(cmd):4.2f} | inference {infer_ms:4.0f} ms   ", end='', flush=True)
            precise_wait(t_cycle_end)
            k += 1
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        print()
        robot.close()                       # the robot first: disable the hand and restore its settings
        planner.stop()
        if key_counter is not None:
            key_counter.stop()
        if log['t']:
            np.savez(log_path, **{k: np.array(v) for k, v in log.items()}, open_pose=open_pose, ckpt=ckpt)
            print(f"Saved this session to {log_path}")


if __name__ == '__main__':
    main()
