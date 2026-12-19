# ParameterWord：可编辑文档适配器维护

[English](README.md) · **简体中文**

ParameterWord 是一个用于编辑模型参数中所存事实的研究原型。编辑者可以编译一条事实、提交修订候选、检查修订对其他答案的影响，并查询或恢复历史版本。PW-Studio 提供浏览器操作界面。

[观看 1 分 59 秒演示](video/ParameterWord.mp4) · [模型代码与训练说明](models/README.md) · [Studio 使用指南](03_demo_system/README.md)

演示通过两次请假政策编辑展示完整流程。Studio 拒绝一次修订，发布更正后的草稿，读取并恢复早期版本。视频基于实际界面录制，缩短了等待时间，并配有英文旁白和字幕。

## 模型与数据集

| 资源 | 内容 |
|---|---|
| [Hugging Face 训练权重](https://huggingface.co/mllmagent/ParameterWord) | ParameterWord 针对 Qwen3.5-4B 和 Llama-3.1-8B 训练的 D2L 生成器权重。下载与所选基座匹配的检查点。 |
| [Hugging Face 完整数据集](https://huggingface.co/datasets/mllmagent/ParameterWord) | ParameterWord 完整基准数据。[数据指南](data/README.md)说明了数据划分、评测分组和校验命令。 |

PW-LoRA（D2L_train）使用上述生成器权重。运行实际编译还需单独下载 Qwen 或 Llama 基座权重。如果 Hugging Face 提示登录，请使用拥有对应仓库访问权限的账号。

## 快速开始

### 运行测试

使用 Linux 和 Python 3.12，在仓库根目录运行以下命令。先安装与硬件兼容的 PyTorch，再安装其余依赖。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash 03_demo_system/studio.sh -m pytest -q -rs 03_demo_system/tests
```

测试覆盖版本发布、更新失败、历史读取、回滚、HTTP API，以及六种配置的会话创建。确定性测试使用本地测试数据，无需模型权重。三项可选的等价性测试依赖独立的参考实现，缺少参考实现时会跳过。

### 启动 PW-Studio

```bash
bash 03_demo_system/studio.sh
```

在运行服务的主机上打开 `http://127.0.0.1:7860`。界面和健康检查可在 CPU 上运行。实际编译与模型查询需要 CUDA GPU 和所选基座。模型从本地离线加载。

| 本地目录或文件路径模式 | 用途 |
|---|---|
| `link/models/Qwen3.5-4B/` | Qwen 基座和分词器 |
| `link/models/Llama-3.1-8B/` | Llama 基座和分词器 |
| `link/models/ParameterWord/*/qwen*/best_dev.safetensors` | Qwen D2L 生成器权重 |
| `link/models/ParameterWord/*/llama*/best_dev.safetensors` | Llama D2L 生成器权重 |

D2L 编译只需准备所选基座对应的生成器权重。可用 `PW_OUTPUT_ROOT` 指定私有会话目录，用 `PW_PYTHON` 选择 Python 可执行文件。[Slurm 示例](03_demo_system/studio.slurm)申请一张 GPU，并继承提交环境。

## 修订流程

1. **编译。** 编译器遮蔽提示中的已登记答案，冻结基座并拟合局部更新。PW-LoRA 拟合低秩因子，PW-LoRA（D2L_train）微调生成的因子，PW-KV 学习键值前缀。
2. **验证。** Studio 检查模型能否召回目标答案。Full Gate 还检查受保护的文本范围，并比较启用和关闭候选块时的答案。验证可能漏掉部分回归。
3. **发布。** 写入成功后，系统记录新版本并更新当前绑定。读取历史版本时，当前版本保持不变。回滚会发布一个引用旧知识块的新版本。

## 论文与代码

| 模块 | 实现 |
|---|---|
| Studio 与版本管理 | [浏览器 API](03_demo_system/demo/backend/main.py)、[工作台](03_demo_system/demo/backend/engine.py)、[版本目录](03_demo_system/parameterword_arch/control_plane/cow_catalog.py) |
| 三种编译器 | [知识块写入](models/writer.py)、[PW-LoRA 与 PW-KV](models/local.py)、[生成器](models/hypernetwork.py)、[D2L 微调](models/refinement.py) |
| Adaptive Rank Block Scheduling | [秩块选择](investllm/hier_arbs_final.py)、[路由对比](investllm/hier_router_compare.py)、[读取流程](investllm/pwd2l_arbs.py) |
| 主实验 | [生命周期场景](investllm/pwd2l_data.py)、[基线](investllm/base5x.py)、[带保护的读取](investllm/pw_soft.py)、[分组统计](investllm/pwd2l_5x_score.py) |
| 提交前验证 | [交互验证](03_demo_system/demo/backend/edit_gate.py)、[配对激活](investllm/gate_fresh_pair.py)、[回放指标](investllm/gate_fresh_pair_score.py) |
| 补充实验 | [知识块对照](investllm/supp_blocks.py)、[完整源文档读取](investllm/reviewer.py)、[事务操作](investllm/supp_studio.py)、[在线验证](investllm/reviewer_live.py) |

目标召回衡量监督编译后模型能否回答已登记的问题。知识块对照使用独立问题评估迁移能力。配对验证实验强制激活知识块，并分别使用验证问题和留出问题。其不安全接受率以不安全提案为分母，与主实验的回归比例采用不同的统计口径。

[基准数据与 Studio 记录](data/README.md)包括原始语料、五组评测数据、Studio 案例定义和在线验证表的配对预测。[实验说明](investllm/README.md)列出了评测顺序。模型权重、私有会话和中间缓存存放在仓库之外。
