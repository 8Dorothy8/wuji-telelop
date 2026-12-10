"""
Usage:
Training:
python train_workspace.py --config-name=train_diffusion_unet_lowdim_wuji_grasp_workspace

The original (Columbia) train.py, for workspace-style configs as in README.md; this fork's train.py runs the
global-config SessionTrainer configs instead.
"""

import os as _os
import sys as _sys
# This file is kept in the wuji-telelop repo and linked into the lab's diffusion_policy checkout. Python searches the
# folder of the real file first, which holds only this task's files: put the lab checkout first so `diffusion_policy`
# is its full package.
DIFFUSION_POLICY_ROOT = _os.environ.get("DIFFUSION_POLICY_ROOT", _os.path.expanduser("~/Libraries/diffusion_policy"))
_sys.path.insert(0, DIFFUSION_POLICY_ROOT)
import sys
# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode='w', buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode='w', buffering=1)

import hydra
from omegaconf import OmegaConf
import pathlib
from diffusion_policy.workspace.base_workspace import BaseWorkspace

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(DIFFUSION_POLICY_ROOT).joinpath(
        'diffusion_policy','config'))
)
def main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers
    # will use the same time.
    OmegaConf.resolve(cfg)

    cls = hydra.utils.get_class(cfg._target_)
    workspace: BaseWorkspace = cls(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
