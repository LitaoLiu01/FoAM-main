<h1 align="center">FoAM</h1>
<p align="center"><b>Foresight-Augmented Multi-Task Imitation Policy for Robotic Manipulation</b></p>
<p align="center">AAAI 2026 (Oral)</p>

<p align="center">
  <a href="https://projfoam.github.io/"><img src="https://img.shields.io/badge/Project-Page-1e3a8a"></a>
  <a href="https://arxiv.org/abs/2409.19528"><img src="https://img.shields.io/badge/arXiv-2409.19528-b31b1b"></a>
  <a href="https://github.com/LitaoLiu01/FoAM-benchmark"><img src="https://img.shields.io/badge/Code-FoAM--benchmark-16a34a"></a>
  <a href="https://github.com/ProjFOAM/FoAM-dataset"><img src="https://img.shields.io/badge/Data-FoAM--dataset-f97316"></a>
</p>

<p align="center">
Litao Liu, Wentao Wang, Yifan Han, Zhuoli Xie, Pengfei Yi, Junyan Li, Yi Qin, Wenzhao Lian
</p>

This repository contains the training and simulation evaluation code for FoAM and the baselines
used with it. See the [project page](https://projfoam.github.io/) for videos and results.

## Repository structure

```text
├── imitate_episodes.py                  # Entry point for training and evaluation
├── policy.py                            # Policy wrappers: FoAM and baselines
├── detr/                                # Network architectures
├── sim_env.py, ee_sim_env.py            # Joint-space and end-effector-space simulation
├── scripted_policy.py                   # Scripted experts
├── random_initialize_envs.py            # Object pose initialization
├── GetMultiGoalCondition4Inference.py   # Goal images and task embeddings for evaluation
├── constants.py                         # Task configuration
├── TEXT_EMBEDDINGS*.json                # Precomputed language embeddings
├── SimEnvs/                             # MuJoCo models, assets and data generation per scenario
├── scripts/                             # Batch evaluation launchers
└── tools/                               # Goal image preprocessing
```

## Installation

```bash
git clone https://github.com/LitaoLiu01/FoAM-main.git
cd FoAM-main
conda env create -f environment.yaml
conda activate foam
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

A CUDA GPU is required for training and evaluation. Run all commands below from the repository root.

## Data preparation

1. Generate demonstrations for one or more scenarios with
   [FoAM-benchmark](https://github.com/LitaoLiu01/FoAM-benchmark), and arrange them as follows:

   ```text
   train_data/
   ├── scenario_1/
   │   ├── subtask_1/
   │   │   ├── episode_0.hdf5
   │   │   └── ...
   │   └── subtask_2/
   └── scenario_2/
   ```

2. Add the goal image, taken from the last frame, to every demonstration. This modifies the HDF5
   files in place.

   ```bash
   python tools/GetGoalImage_ALLSimDemo.py --dataset_dir ./train_data --max_steps 450
   ```

## Training

```bash
python imitate_episodes.py \
    --policy_class FoAM \
    --ambiguity_env_name SimOpenDrawer \
    --task_name sim_open_cabinet_bottom_drawer \
    --dataset_dir ./train_data \
    --ckpt_dir ./ckpt \
    --run_name multi_task_run \
    --multi_task --use_goal_img --use_redundant_task_emb \
    --kl_weight 10 --huber_weight 0.001 \
    --chunk_size 450 --hidden_dim 512 --dim_feedforward 3200 \
    --batch_size 16 --num_epochs 2000 --lr 1e-5 --seed 0
```

| Argument | Meaning |
|---|---|
| `--policy_class` | `FoAM`, `FoAM_wo_MPH`, `G_img_ACT`, `MT-ACT`, `BAKU` or `RT-1` |
| `--ambiguity_env_name` | `SimOpenDrawer` or `SimALLTasks`, defined in `constants.py` |
| `--use_goal_img` | Condition the policy on a goal image |
| `--use_redundant_task_emb` | Use the language embeddings in `TEXT_EMBEDDINGS_80.json` |

For training, the choice of language embeddings is set by `is_use_redundant_task_emb` in
`constants.py`. The `--use_redundant_task_emb` flag controls it during evaluation.

## Evaluation

Run the training command again with `--eval`. It loads `policy_best.ckpt` from `--ckpt_dir` and
evaluates the task given by `--task_name`. Add `--onscreen_render` to watch the rollout.

To evaluate many tasks at once, edit the paths and the task list in `scripts/InferCommand_FoAM.py`,
then run `python scripts/InferCommand_FoAM.py`.

## Citation

```bibtex
@misc{liu2024foamforesightaugmentedmultitaskimitation,
      title={FoAM: Foresight-Augmented Multi-Task Imitation Policy for Robotic Manipulation},
      author={Litao Liu and Wentao Wang and Yifan Han and Zhuoli Xie and Pengfei Yi and Junyan Li and Yi Qin and Wenzhao Lian},
      year={2024},
      eprint={2409.19528},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2409.19528}
}
```

## License

Released under the [MIT License](LICENSE). The code under `detr/` is modified from
[DETR](https://github.com/facebookresearch/detr) and keeps its [Apache 2.0 license](detr/LICENSE).
