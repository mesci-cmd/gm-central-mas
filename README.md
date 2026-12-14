# 面向中心型 MAS 的 G-Memory 迁移

本仓库用于研究**中心型多智能体系统中的角色个性化历史记忆选择**，并将
G-Memory 风格的跨任务记忆迁移到两个可执行环境：

- **AppWorld**：包含 Manager、Analyst、Executor 和 Verifier 四类角色；
- **ALFWorld**：采用 Manager 与 Executor 协作的顺序式中心化工作流。

仓库包含 H0、A0、A1、A3 和 AI-A3 五类实验的完整代码、宿主 MAS、角色
Prompt、工具协议、G-Memory 注入与审计工具。本仓库不重新分发基准数据集、
模型权重或原始实验输出。

## 实验条件

| 条件 | 实验目的 | 跨任务记忆 |
|---|---|---|
| H0 | 生成训练轨迹 | 无 |
| A0 | 在官方测试集上运行无记忆基线 | 无 |
| A1 | 让所有角色接收同一份完整的成功 H0 轨迹 | 有，完整共享 |
| A3 | 由人工为不同角色选择相关历史片段 | 有，角色个性化 |
| AI-A3 | 由 AI 自动为不同角色选择相关历史片段 | 有，角色个性化 |

核心研究问题是：**面对同一份团队历史，为每个角色选择与其当前工作相关的
内容，能否比让所有角色阅读完整轨迹取得更好的结果？当模型能力增强后，
这种个性化选择还能带来多少收益？**

## 仓库结构

```text
gm-central-mas/
├── hosts/
│   ├── appworld_mas/        # AppWorld 中心型 MAS 与 G-Memory 桥接
│   ├── sequential_mas/      # ALFWorld 环境与团队协作基础组件
│   └── legomem_port/        # ALFWorld 宿主与 LEGOMem 记忆代码
├── integration/
│   └── gmemory_integration/ # 官方 G-Memory 的项目适配层
├── experiments/
│   ├── common/              # 历史轨迹规范化与共享工具
│   ├── h0/                  # 训练轨迹生成
│   ├── a0/                  # 无记忆测试与角色首轮快照提取
│   ├── a1/                  # 完整共享历史实验
│   ├── a3/                  # 人工角色个性化片段实验
│   └── ai_a3/               # AI 自动选择片段、提示词与实验
├── configs/                 # 模型部署和实验运行配置
├── requirements/
├── scripts/
└── docs/
```

## 主要内容

- AppWorld 的中心型角色协议、Prompt、任务交接、环境桥接、产物记录、
  模型客户端、G-Memory 注入和评测入口；
- ALFWorld 的顺序式环境、角色协议、团队协作和运行入口；
- AppWorld 与 ALFWorld 的 H0、A0、A1、A3、AI-A3 实验代码；
- AI-A3 角色化历史片段选择提示词；
- Qwen3.5-9B、vLLM、请求参数和任务执行预算的固定实验配置；
- 项目自有的 `gmemory_integration` 适配层，用于连接
  `appworld_mas/gmemory_bridge.py` 与官方 G-Memory；
- 固定到指定提交的官方 G-Memory 安装脚本；
- JSONL 事件、完整轨迹、记忆注入、Token 消耗和角色调用的审计记录。

## 快速开始

安装步骤详见 [docs/setup.md](docs/setup.md)，完整实验顺序详见
[docs/reproduce.md](docs/reproduce.md)。

```bash
git clone https://github.com/mesci-cmd/gm-central-mas.git
cd gm-central-mas

python -m venv .venv
source .venv/bin/activate

pip install -e . -r requirements/memory.txt
./scripts/setup_gmemory.sh
cp .env.example .env
```

随后配置外部的模型服务、Tokenizer 和基准环境路径：

```bash
export MODEL_BASE_URL=http://127.0.0.1:8001/v1
export MODEL_NAME=Qwen/Qwen3.5-9B
export TOKENIZER_PATH=/path/to/tokenizer

export APPWORLD_ROOT=/path/to/appworld_root

export ALFWORLD_CONFIG=/path/to/alfworld/configs/base_config.yaml
export ALFWORLD_DATA=/path/to/alfworld/data
export ALFWORLD_TRAIN_ROOT=/path/to/alfworld/data/json_2.1.1/train
```

运行环境自检：

```bash
python scripts/check_environment.py
```

## 常用命令

```bash
# H0：生成训练轨迹
RUN_ROOT=/path/to/runs/h0 \
bash experiments/h0/run_h0_full.sh

# A0：在官方测试集上运行无记忆基线
RUN_ROOT=/path/to/runs/a0 \
bash experiments/a0/run_a0_appworld_full.sh

RUN_ROOT=/path/to/runs/a0 \
bash experiments/a0/run_a0_alfworld_full.sh

# A3：运行人工选择的角色个性化片段
SELECTION_FILE=/path/to/selection.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_memory \
OUTPUT=/path/to/runs/a3_appworld \
bash experiments/a3/run_a3_appworld.sh

# AI-A3：使用 AI 选择结果，但复用同一套片段注入与执行逻辑
SELECTION_FILE=/path/to/ai_selection.json \
RENDERED_MEMORY_ROOT=/path/to/rendered_memory \
OUTPUT=/path/to/runs/ai_a3_alfworld \
bash experiments/ai_a3/run_ai_a3_alfworld.sh
```

A0、A1、A3 和 AI-A3 的完整执行顺序见
[docs/reproduce.md](docs/reproduce.md)。

## AI-A3 提示词与实验配置

AI 自动片段选择所使用的提示词同时提供可在线查看的 Markdown 版本和原始
Word 版本：

- [片段选择提示词（Markdown）](experiments/ai_a3/prompts/片段选择提示词.md)
- [片段选择提示词（原始 Word）](experiments/ai_a3/prompts/片段选择提示词.docx)

完整模型部署与实验运行配置同样提供两种格式：

- [实验配置（Markdown）](configs/实验配置.md)
- [实验配置（原始 Word）](configs/实验配置.docx)

该配置固定了 Qwen3.5-9B 的模型 revision、vLLM 与依赖版本、模型服务启动
参数、关闭 thinking 的请求设置，以及客户端 65536 Token 上下文和单任务
执行预算。正式运行前应先核对模型中英文名称、量化方式、工具调用解析方式、
上下文预算和任务顺序，不能只核对模型名称。

## 外部依赖

本仓库不包含基准数据集、模型权重、AppWorld 或 ALFWorld 的源代码，也不
复制官方 G-Memory 的 Git 历史。`scripts/setup_gmemory.sh` 会安装本迁移
代码所固定的官方版本：

```text
bingreeky/GMemory@7b581c51d993bd600df14691d101d7e601040cc6
```

相关说明见 [third_party/README.md](third_party/README.md) 和
[docs/dependency_paths.md](docs/dependency_paths.md)。

## 输出与比较

每次运行都会记录实际配置、任务顺序、源码哈希、逐任务事件、完整轨迹、
最终结果、Token 消耗和汇总指标。角色个性化记忆实验还会额外记录注入的
历史文本、记忆文件路径和 SHA-256 校验值。

这些产物支持逐题配对比较，而不只是比较总体成功率。建议报告：

- 成功率；
- 由错转对与由对转错的题目数量；
- 逐任务输入、输出、记忆及总 Token；
- 记忆生成和选择开销；
- 关键细节遗漏、协议错误和记忆注入记录；
- 不同任务类型上的分项结果。

## 研究代码说明

本仓库属于研究原型。基准版本、模型部署方式和推理参数都可能影响最终结果。
进行严格比较时，所有实验条件应使用相同的模型版本、Tokenizer、任务顺序、
Prompt、工具调用预算和评测器。

## 引用

如果使用官方 G-Memory 实现，请引用：

```bibtex
@article{zhang2025g-memory,
  title={G-Memory: Tracing Hierarchical Memory for Multi-Agent Systems},
  author={Zhang, Guibin and Fu, Muxin and Wan, Guancheng and Yu, Miao and Wang, Kun and Yan, Shuicheng},
  journal={arXiv preprint arXiv:2506.07398},
  year={2025}
}
```
