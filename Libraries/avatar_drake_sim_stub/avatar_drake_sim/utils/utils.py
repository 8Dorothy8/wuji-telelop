"""PLACEHOLDER (see sims/sandbox/sandbox_common.py): the one helper rollout.py imports."""
import yaml


def load_yaml_config(path):
    with open(path) as f:
        return yaml.safe_load(f)
