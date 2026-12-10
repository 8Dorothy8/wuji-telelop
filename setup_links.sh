#!/usr/bin/env bash
# Link the workspace paths the code runs from to this repo. Never overwrites a real file or folder.
set -euo pipefail
REPO="$(cd "$(dirname "$0")" && pwd)"
DP="${DIFFUSION_POLICY_ROOT:-$HOME/Libraries/diffusion_policy}"
link() {  # link <path in repo> <where it runs from>
    local src="$REPO/$1" dst="$2"
    if [ -L "$dst" ]; then ln -sfn "$src" "$dst"
    elif [ -e "$dst" ]; then echo "skip: $dst exists and is not a link (move it away first)"; return
    else mkdir -p "$(dirname "$dst")"; ln -s "$src" "$dst"; fi
    echo "$dst -> $src"
}
link metaquest "$HOME/metaquest"
link wuji/wuji-control "$HOME/wuji/wuji-control"
link wuji/README.md "$HOME/wuji/README.md"
link Libraries/avatar_drake_sim_stub "$HOME/Libraries/avatar_drake_sim_stub"
if [ -d "$DP/diffusion_policy" ]; then
    (cd "$REPO/Libraries/diffusion_policy" && find . -type f ! -path '*/__pycache__/*' | sed 's|^\./||') | while read -r f; do
        link "Libraries/diffusion_policy/$f" "$DP/$f"
    done
else
    echo "skip: no lab diffusion_policy checkout at $DP (clone it first)"
fi
