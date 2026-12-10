# wuji-telelop

Quest 3 hand-tracking teleoperation of the Wuji Hand 2, and a diffusion policy that learns a "hold my hand" grasp
from live teleop demos. The folders mirror the workspace they run in:

| In this repo | Runs from | What it is |
|---|---|---|
| `metaquest/` | `~/metaquest` | Quest WebXR page + server, retargeting, teleop (preview / sim / real), ROS 2 nodes, touch tools |
| `wuji/wuji-control/` | `~/wuji/wuji-control` | Wuji pose routines (sim and real) and the gains / torque limits teleop uses |
| `wuji/README.md` | `~/wuji/README.md` | Notes on the hand and the Wuji folders |
| `Libraries/diffusion_policy/` | inside `~/Libraries/diffusion_policy` | **Only this task's files**, at their paths in the lab repo (see below) |
| `Libraries/avatar_drake_sim_stub/` | `~/Libraries/avatar_drake_sim_stub` | Placeholder for the lab's `avatar_drake_sim` (training imports it; no sim is used) |

On this PC the code lives here, in `~/wuji-telelop`, and the "Runs from" paths are links to it (`setup_links.sh`),
so every command keeps its usual path.

## Not in this repo (other people's code), pinned versions

| Path | Repo | Version |
|---|---|---|
| `~/Libraries/diffusion_policy` | https://github.com/NU-Haptics-Lab/diffusion_policy | branch `global-config-manager`, commit `64836dd` |
| `~/wuji/wuji-sdk-examples` | https://github.com/wuji-technology/wuji-sdk | commit `9bf6936` (SDK v2026.12.7) |
| `~/wuji/wuji-sim` | https://github.com/wuji-technology/wuji-sim | commit `af850ca` |

Also not here: the Quest TLS key/cert (make your own with openssl), hand-tracking recordings, the demo dataset and
trained models (`~/Libraries/diffusion_policy/data/`, gitignored there).

## Setup on a new machine

    git clone https://github.com/8Dorothy8/wuji-telelop.git ~/wuji-telelop
    # clone the three repos above to the paths shown, at those versions, then:
    ~/wuji-telelop/setup_links.sh
    # robodiff env (the lab repo's conda env) also needs:
    pip install -e ~/Libraries/avatar_drake_sim_stub
    pip install pandas pynput "diffusers==0.31.0" wuji_sdk==2026.12.7

## The hold-my-hand policy (run from ~/Libraries/diffusion_policy with the robodiff env)

    python demo_wuji_grasp.py                     # record live teleop demos (moves the hand)
    python train_workspace.py --config-name=train_diffusion_unet_lowdim_wuji_grasp_workspace
    python eval_wuji_grasp.py -i data/outputs/<run>/checkpoints/latest.ckpt [--temporal_ensemble 0.1]   # moves the hand

See `metaquest/README.md` for the teleop itself.
