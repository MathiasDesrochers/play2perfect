"""Lane R, step 3: their offline batch eval (evaluation/eval_offline.py, worker mode) for ONE problem,
with the env's seed set (their driver sets none; the rl_games Runner seeds only after the env is built).

Same rule as theirs: N parallel envs, each env's FIRST episode is one i.i.d. trial, the policy
deterministic, DR and observation noise off (their EVAL_DR_OFF_OVERRIDES), episodes ending within
--min-episode-steps discarded as unstable inits. Prints their RESULT_JSON line, plus the seed.

    p2p_isaac $P2P/wt/p2p/repro repro/eval_batch.py --problem tight_insertion \
        --checkpoint-path $P2P/checkpoints/pretrained_assembly/tight_insertion/model.pth --num-envs 512 --seed 0
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # ti/ (_evalfix)

import evaluation.eval_offline as eo  # noqa: E402

parser = eo._build_parser()
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--env-override", action="append", default=[], metavar="KEY=VALUE",
                    help="extra env cfg override, e.g. env.episode_length_s=20 (repeatable; lane R, screwing check)")
args = parser.parse_args()
print(f"EVAL_SEED {args.seed}", flush=True)

_orig_run_worker = eo.run_worker


def _patched_worker(a):
    import evaluation.eval_isaacsim as ei

    orig_load = ei._load_env_cfg

    def _load_seeded(task):
        import _evalfix  # lane TI, decision 22: the eval's seed reaches the starts; TI_SAPG_ID

        _evalfix.apply(a.seed)
        cfg = orig_load(task)
        cfg.seed = int(a.seed)
        return cfg

    ei._load_env_cfg = _load_seeded

    if a.env_override:
        extra = dict(kv.split("=", 1) for kv in a.env_override)
        print(f"EVAL_ENV_OVERRIDES {extra}", flush=True)
        orig_apply = ei._apply_env_overrides

        def _apply_with_extra(cfg, **kw):
            kw["extra_overrides"] = {**kw.get("extra_overrides", {}), **extra}
            return orig_apply(cfg, **kw)

        ei._apply_env_overrides = _apply_with_extra
    return _orig_run_worker(a)


sys.exit(_patched_worker(args))
