# Sourced by lane TI's scripts (lane R's repro/_run_py.sh from p2p/repro, copied unchanged): run_py <args> runs the Isaac venv's python with this worktree first on the path.
# P2P_CONTAINER=1 runs it in hormoz's apptainer container. Needs $P2P (source $P2P/env.sh) and $WT.
run_py() {
  if [ "${P2P_CONTAINER:-0}" = 1 ]; then
    P2P_PWD="$WT" "$P2P/bin/p2p_container" env PYTHONPATH="$WT" PYTHONNOUSERSITE=1 "$P2P/envs/isaacsim/bin/python" "$@"
  else
    mkdir -p "$P2P/share/isaac-home"
    (cd "$WT" && env -u PYTHONPATH PYTHONNOUSERSITE=1 HOME="$P2P/share/isaac-home" PYTHONPATH="$WT" "$P2P/envs/isaacsim/bin/python" "$@")
  fi
}
