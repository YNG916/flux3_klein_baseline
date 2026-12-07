# CW v2 实验运行手册

在已分配的单节点四卡 H100 交互 shell 中进入仓库。新实验和续跑使用同一个命令。

```bash
./mvwd cw run start "$SLURM_JOB_ID" 20261207_cwv2_full10ep_4h100_v1
```

首次启动时，入口冻结实验配置并检查监督缓存。续跑时使用**原实验名**，恢复最近完整 checkpoint 的模型、optimizer、数据游标和各 rank RNG。默认配方为 `configs/cw/full.json`。首次使用其他配方时带上 `--config PATH`。已有实验使用冻结的配方，CUDA 验收通过后才启动训练。

入口在交互节点创建 detached tmux 会话，启动命令立即返回。保留 Slurm allocation 至预期结束时间。直接在计算节点的 tmux 里运行可承受终端断开，节点墙时结束时由完整 checkpoint 接力。到达新 allocation 后使用原实验名和新的任务 ID 运行同一条命令。 从节点外脚本发起时，`slurm/cw_tmux_keeper.sh` 可作为 CPU-only Slurm step 的主进程，持续持有 GPU 节点上的 tmux。

## 查看与控制

以下两条命令可在共享工作区运行，输出后立即退出。

```bash
./mvwd cw run status 20261207_cwv2_full10ep_4h100_v1
./mvwd cw run logs 20261207_cwv2_full10ep_4h100_v1 --lines 40
```

在会话所在节点可用 `tmux -L "cw-$SLURM_JOB_ID" attach -t EXPERIMENT` 查看控制会话，按 `Ctrl-b d` 脱离。实际训练和生成日志保存在磁盘。需要手动提前停训时，将控制日志显示的 `STOP_REQUESTED` 路径作为空文件创建。训练会在同步 optimizer 边界保存。分配时限将到时，交互启动器会提前请求同样的保存和停止。

## 固定评估节点

| Optimizer updates | 自动保存与检查 |
| ---: | --- |
| 10 | 前 10 步的 loss、梯度范数和显存 |
| 100 | 固定 18 张验证视角完整 50 步去噪，记录实际 BF16 注入 |
| 500 | 同 checkpoint 的 Full vs No-feedback，并比较原 FLUX |
| 1,000 | Full vs Read-only / No-geometry，保存几何位移、置信度和配对指标 |
| 2,325 | 重复配对评估，另用每个验证场景五个 episode 跑扩大样本 |
| 23,250 | 固定最终 checkpoint，完整 test 和 seeds 42/43/44，与原 FLUX 正式对比 |

所有预览干预共享相机、提示词、图像种子和 checkpoint。生成保持 GT-free，后续评估和图表在完整生成后读取 GT。正式比较要求相同测试视角、配对可见像素和指标后端。训练目标为原定 23,250 次更新，进入每个评估节点后继续同一轨迹。

## 目录

以 `artifacts/cw_v2/experiments/EXPERIMENT/` 为根目录。

| 路径 | 内容 |
| --- | --- |
| `config.json`、`manifest.json` | 冻结配置和来源 |
| `reports/launches/` | 每次启动或续跑的命令、节点、tmux、日志和 CUDA 验收记录 |
| `reports/milestones/` | 固定验证清单、逐节点回执和并排图 |
| `logs/`、`steps/` | 控制器日志、各阶段日志和运行状态 |
| `training/ATTEMPT/` | 同一轨迹的模型、optimizer 和 RNG 断点 |
| `predictions/`、`evaluations/` | GT-free 预测、比较图、评估结果 |

正式实验采用上述交互入口。底层 `./mvwd cw train/infer/eval/review` 和旧 batch 文档保留给单阶段诊断或历史复现。训练中途使用底层命令前，先让当前控制器在明确的断点退出，保留每个固定评估 checkpoint。
