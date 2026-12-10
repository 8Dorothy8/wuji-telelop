# Wuji Hand 2 workspace

| Folder | What it is |
|---|---|
| `wuji-control/` | **Your own scripts.** `sim_poses.py` drives the simulated hand through poses. `diagnostics/` has the instrumented sweep used to investigate the grinding noise, plus its recording. |
| `wuji-sdk-examples/` | Wuji's official SDK examples (release v2026.12.7) with a ready Python environment in `.venv`. |
| `wuji-sim/` | Wuji's official MuJoCo simulator setup. Run outputs (images, videos) go to `wuji-sim/artifacts/`. |
| `device-logs/` | Shortcut to the SDK and CLI log files (`~/.wuji/logs`). |

## Hand
- Serial WH2JA01260825004, left hand, firmware 3.2.0, IP 192.168.51.31 (port 50001)
- USB Ethernet adapter on this PC: `enxa42a9544899c` (192.168.51.50)
- Only one program can be connected to the hand at a time.

## Common commands
Real hand (SDK examples):
    cd ~/wuji/wuji-sdk-examples && source .venv/bin/activate
    python examples/python/wuji_hand_2/0_connect.py          # read-only check
    python examples/python/wuji_hand_2/8_position_mode.py    # moves the hand
    python ~/wuji/wuji-control/real_poses.py --dry-run        # sim_poses routine, no hand needed
    python ~/wuji/wuji-control/real_poses.py --slow 3         # sim_poses routine on the real hand (1/3 speed)

Simulator:
    cd ~/wuji/wuji-sim
    pixi run -e mujoco python ~/wuji/wuji-control/sim_poses.py              # viewer window
    pixi run -e mujoco python ~/wuji/wuji-control/sim_poses.py --headless   # writes a video

Firmware check:  wuji firmware check --sn WH2JA01260825004

If you move this folder, rebuild the environments:
    cd ~/wuji/wuji-sdk-examples && rm -rf .venv && uv venv .venv && uv pip install --python .venv/bin/python wuji-sdk==2026.12.7 numpy
    cd ~/wuji/wuji-sim && rm -rf .pixi/envs && pixi install --locked -e mujoco
