from __future__ import annotations

from train_torchrl_ccrl_base import (
    parse_stage_args,
    run_stage_training,
)


def main():
    cfg = parse_stage_args()
    run_stage_training(cfg)


if __name__ == "__main__":
    main()
