#!/usr/bin/env python3
"""Read-only look at what the Wuji Hand 2 can sense: fingertip tactile modules and joint states.

Never enables, disables, moves, configures or calibrates the hand: it only connects, reads and
subscribes, then disconnects. Only one program can be connected to the hand at a time.

    ~/wuji/wuji-sdk-examples/.venv/bin/python ~/metaquest/tools/probe_sensors.py [--seconds 3]
"""
import argparse
import json
import sys
import time

from wuji_sdk import SdkManager, WujiHand2

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--seconds", type=float, default=3.0, help="how long to sample each stream")
    parser.add_argument("--sn", help="connect to this serial number")
    args = parser.parse_args()

    manager = SdkManager.instance()
    subs = []
    try:
        hand = (manager.connect(sn=args.sn, device_name="sensor_probe") if args.sn
                else manager.auto_connect(device_name="sensor_probe"))
        if not isinstance(hand, WujiHand2):
            raise RuntimeError(f"expected Wuji Hand 2, got {type(hand).__name__}")
        print(f"Connected (read-only): {hand.serial_number}, {hand.handedness()}")

        # ---- fingertip tactile modules
        online = list(hand.fingertip_online())
        print("\n== Fingertip tactile modules online:", dict(zip(FINGERS, online)))
        for finger, is_online in zip(FINGERS, online):
            if not is_online:
                continue
            print(f"\n-- {finger}")
            try:
                status = getattr(hand, f"fingertip_{finger}_status")().get()
                print(f"   status: model={status.model} state={status.state}")
            except Exception as error:
                print(f"   status: failed ({error})")
            try:
                info = getattr(hand, f"fingertip_{finger}_info")().get()
                print(f"   info: device_type={info.device_type} model={info.model} rate_hz={info.rate_hz}")
                fmt = info.format
                try:
                    fmt = json.dumps(json.loads(fmt), indent=None)[:1500]
                except Exception:
                    fmt = str(fmt)[:1500]
                print(f"   format: {fmt}")
            except Exception as error:
                print(f"   info: failed ({error})")
            try:
                sub = getattr(hand, f"fingertip_{finger}_data")().subscribe()
                subs.append(sub)
                frames, first, last = 0, None, None
                t_end = time.monotonic() + args.seconds
                while time.monotonic() < t_end:
                    while (frame := sub.recv()) is not None:
                        frames += 1
                        first = first or frame
                        last = frame
                    time.sleep(0.005)
                rate = frames / args.seconds
                print(f"   data: {frames} frames in {args.seconds:.0f} s (~{rate:.0f} Hz)")
                if last is not None:
                    data = last.data
                    print(f"   last frame: type={type(data).__name__} len={len(data)} "
                          f"first values={list(data[:24])}")
            except Exception as error:
                print(f"   data: failed ({error})")

        # ---- joint states (motors are NOT enabled here, so effort should be about 0)
        print("\n== Joint states (motors not enabled)")
        sub = hand.joint_states().subscribe()
        subs.append(sub)
        frames, last = 0, None
        t_end = time.monotonic() + args.seconds
        while time.monotonic() < t_end:
            while (frame := sub.recv()) is not None:
                frames += 1
                last = frame
            time.sleep(0.005)
        print(f"   {frames} frames in {args.seconds:.0f} s (~{frames / args.seconds:.0f} Hz)")
        if last is not None:
            for j in sorted(last.joints, key=lambda j: WujiHand2.nid_to_joint_index(j.nid))[:8]:
                print(f"   joint {WujiHand2.nid_to_joint_index(j.nid):2d}: position={j.position} "
                      f"velocity={j.velocity} effort={j.effort}")
            print(f"   ... ({len(last.joints)} joints in the frame)")
    finally:
        for sub in subs:
            try:
                sub.close()
            except Exception:
                pass
        manager.disconnect_all()
        print("\nDisconnected. Nothing was changed on the hand.")


if __name__ == "__main__":
    sys.exit(main())
