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


r"""
python .\train_torchrl_ccrl_ccppo.py ^
    --stage_name s1_map1 ^
    --stage_index 1 ^
    --train_maps CCRLMaps\train_map_l1.npy ^
    --eval_maps CCRLMaps\train_map_l1.npy ^
    --device cuda ^
    --num_envs_per_map 64 ^
    --env_count_decay 2.0 ^
    --min_num_envs_per_map 1 ^
    --eval_num_envs 32 ^
    --max_steps 1500 ^
    --rollout_length 128 ^
    --minibatch_size 512 ^
    --ppo_epochs 4 ^
    --learning_rate 2e-4 ^
    --learning_rate_final 2e-4 ^
    --learning_rate_anneal_updates 2000 ^
    --entropy_coef 0.001 ^
    --entropy_coef_final 0.0002 ^
    --entropy_anneal_updates 2000 ^
    --ppo_clip 0.2 ^
    --ppo_clip_final 0.2 ^
    --ppo_clip_anneal_updates 0 ^
    --eval_interval_updates 1 ^
    --map_completion_threshold 0.90 ^
    --stage_eval_window 5 ^
    --stage_completion_threshold 0.90 ^
    --checkpoint_every_updates 25 ^
    --wandb_mode offline ^
    --no-use_tensorboard ^
    --random_init_pose

python .\train_torchrl_ccrl_ccppo.py ^
    --stage_name s2_map1_map2 ^
    --stage_index 2 ^
    --train_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy ^
    --eval_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy ^
    --device cuda ^
    --num_envs_per_map 32 ^
    --env_count_decay 2.0 ^
    --min_num_envs_per_map 2 ^
    --eval_num_envs 32 ^
    --max_steps 1500 ^
    --rollout_length 128 ^
    --minibatch_size 512 ^
    --ppo_epochs 2 ^
    --learning_rate 1e-4 ^
    --learning_rate_final 1e-4 ^
    --learning_rate_anneal_updates 1000 ^
    --entropy_coef 0.001 ^
    --entropy_coef_final 0.0002 ^
    --entropy_anneal_updates 2000 ^
    --ppo_clip 0.2 ^
    --ppo_clip_final 0.2 ^
    --ppo_clip_anneal_updates 0 ^
    --eval_interval_updates 1 ^
    --map_completion_threshold 0.95 ^
    --stage_eval_window 5 ^
    --stage_completion_threshold 0.90 ^
    --checkpoint_every_updates 25 ^
    --wandb_mode offline ^
    --no-use_tensorboard ^
    --no-random_init_pose

第三阶段：加载第二阶段 best，训练 `map1 + map2 + map3`。
这里示例设置为：`map1` 不使用 rescue，`map2/map3` 使用 rescue。

python .\train_torchrl_ccrl_ccppo.py ^
    --stage_name s3_map1_map2_map3 ^
    --stage_index 3 ^
    --train_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy .\CCRLMaps\train_map_l3.npy ^
    --eval_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy .\CCRLMaps\train_map_l3.npy ^
    --init_checkpoint trained_models/stage_2_best.pt ^
    --device cuda ^
    --num_envs_per_map 64 ^
    --env_count_decay 4.0 ^
    --min_num_envs_per_map 1 ^
    --eval_num_envs 32 ^
    --max_steps 1500 ^
    --rollout_length 128 ^
    --minibatch_size 512 ^
    --ppo_epochs 4 ^
    --learning_rate 2e-4 ^
    --learning_rate_final 1e-4 ^
    --learning_rate_anneal_updates 1000 ^
    --entropy_coef 0.001 ^
    --entropy_coef_final 0.0002 ^
    --entropy_anneal_updates 2000 ^
    --ppo_clip 0.2 ^
    --ppo_clip_final 0.2 ^
    --ppo_clip_anneal_updates 0 ^
    --eval_interval_updates 10 ^
    --stage_eval_window 5 ^
    --map_completion_threshold 0.95 ^
    --stage_completion_threshold 0.90 ^
    --checkpoint_every_updates 25 ^
    --use_rescue ^
    --rescue_replan_interval_steps 10 ^
    --rescue_map_flags False False True ^
    --wandb_mode offline ^
    --no-use_tensorboard ^
    --random_init_pose

如果当前阶段中断，需要继续训练，
把 `<当前阶段时间戳目录>` 换成实际目录即可。

python .\train_torchrl_ccrl_ccppo.py ^
    --stage_name s3_map1_map2_map3 ^
    --stage_index 3 ^
    --train_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy .\CCRLMaps\train_map_l3.npy ^
    --eval_maps .\CCRLMaps\train_map_l1.npy .\CCRLMaps\train_map_l2.npy .\CCRLMaps\train_map_l3.npy ^
    --resume_checkpoint .\runs_ccrl_stage\<当前阶段时间戳目录>\model\stage_latest.pt ^
    --device cuda ^
    --num_envs_per_map 64 ^
    --env_count_decay 4.0 ^
    --min_num_envs_per_map 1 ^
    --eval_num_envs 32 ^
    --max_steps 1500 ^
    --rollout_length 128 ^
    --minibatch_size 512 ^
    --ppo_epochs 4 ^
    --learning_rate 1e-4 ^
    --learning_rate_final 1e-4 ^
    --learning_rate_anneal_updates 1000 ^
    --entropy_coef 0.001 ^
    --entropy_coef_final 0.0002 ^
    --entropy_anneal_updates 2000 ^
    --ppo_clip 0.2 ^
    --ppo_clip_final 0.2 ^
    --ppo_clip_anneal_updates 0 ^
    --eval_interval_updates 10 ^
    --stage_eval_window 5 ^
    --stage_completion_threshold 0.80 ^
    --checkpoint_every_updates 25 ^
    --use_rescue ^
    --rescue_map_flags False True True ^
    --wandb_mode offline ^
    --no-use_tensorboard ^
    --no-random_init_pose

"""
