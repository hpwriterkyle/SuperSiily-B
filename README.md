# CAN-Qwen3.5-IDS

面向 CAN 总线的窗口检测、帧级定位与取证解释。输入为 64 帧窗口：Dual-View `CANFrameTokenizer` 编码 ID 半字节、字节/位平面与连续时序特征；4 层双向关系注意力 `CANBridgeHead`（`d_can=512`）结合同 ID、时间和载荷关系。`AuxIDSHead` 输出窗口/攻击类别/帧级预测，`CANToQwenProjector` 将特征投影至 `d_llm=2048`，送入 `Qwen/Qwen3.5-2B`。加载后移除视觉塔，CAN 序列使用一维位置重复成 `[3, B, L]` 的 1D M-RoPE。快速检测与语言解释组成双路径；解释无效时输出确定性取证回退，并显式标记 `used_fallback`。

三阶段课程依次完成冻结 Qwen 的模态对齐、LoRA 联合学习与强化泛化。LoRA 的 10 个目标覆盖 `full_attention`、`linear_attention` 与 MLP。导出仅含 CAN 头、LoRA、特殊 token 行和配置，不含冻结的基础模型权重；恢复时必须使用相同基础模型。

## 数据与评测约束

详细规范见 [DATA_CONSTRUCTION_SPEC.md](docs/DATA_CONSTRUCTION_SPEC.md)。核心多模态 prompt 不包含逐帧时间戳或十六进制载荷；ID 置换同步更新输入与标签，时钟缩放同步更新校准统计。反事实 A1–A5 攻击与困难正常瞬态共同训练，避免记忆固定 ID 或把所有载荷变化都判为攻击。

每条独立采集日志先按时间切分 Train/Val/Test，并留出至少 64 帧隔离带，再分别滑窗；不同日志不跨文件拼窗。校准仅使用起始 5 秒正常前导段，同时评测 0 秒冷启动。LOVO 的 Stage 1/2/3 **全部只训练 seen vehicles**：例如留出 Spark 时，训练目录只包含 Sonata、Soul，`lovo_all` 只供训练完成后的评测使用。仅在评测时指定 `--held-out-vehicle` 不能消除此前训练造成的泄漏。

## Windows / RTX 4060 8GB

使用 Python >=3.12 的仓库 `.venv`，先进入位于非 C 盘的仓库。若尚无虚拟环境，先用已安装的 Python 3.12 创建到此路径；以下安装、训练和测试始终使用该环境。缓存和临时目录也放在仓库所在盘：

```powershell
$CacheRoot = Join-Path (Get-Location) '.cache'
$env:TEMP = Join-Path $CacheRoot 'tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:HF_HOME = Join-Path $CacheRoot 'huggingface'
$env:TORCH_HOME = Join-Path $CacheRoot 'torch'
$env:MODELSCOPE_CACHE = Join-Path $CacheRoot 'modelscope'
$env:PIP_CACHE_DIR = Join-Path $CacheRoot 'pip'
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:HF_HOME,$env:TORCH_HOME,$env:MODELSCOPE_CACHE,$env:PIP_CACHE_DIR | Out-Null
.\.venv\Scripts\python.exe -m pip install -e '.[test,quantization]' modelscope
.\.venv\Scripts\pytest.exe tests/test_configs_and_scripts.py -q
.\.venv\Scripts\pytest.exe -q
```

使用与 NVIDIA 驱动兼容的 CUDA 版 PyTorch。离线 compact 是随机初始化的小型真实 Qwen3.5，用于验证训练/导出/推理链路，不代表 2B 模型精度。每次训练使用新的 run ID：

```powershell
.\.venv\Scripts\can-llm-ids.exe train --compact-qwen --synthetic-smoke --run-id local_compact_001
.\.venv\Scripts\can-llm-ids.exe verify-export --compact-qwen --checkpoint-dir artifacts/exported_adapters/local_compact_001 --max-shard-mb 40
powershell.exe -ExecutionPolicy Bypass -File scripts/local_pull_and_verify.ps1 -SkipGitPull -CompactQwen -RunId local_compact_001
```

8GB QLoRA 调试使用 batch=3、累积 8 步、bf16 和梯度检查点。真实输入可为单文件或包含多个 HCRL 记录的目录；HCRL 格式支持按文件名推断攻击种类（特殊命名请使用 CLI `prepare-data --attack-type` 明确指定）。

```powershell
.\.venv\Scripts\can-llm-ids.exe prepare-data --input E:/datasets/Car-Hacking --format hcrl --vehicle-id CarHacking --output-dir data/processed/local_single
.\.venv\Scripts\can-llm-ids.exe train --data-dir data/processed/local_single --base-model Qwen/Qwen3.5-2B --load-in-4bit --model-config configs/model_qwen35_2b.yaml --config configs/local_debug_8gb.yaml --run-id local_qlora_001
.\.venv\Scripts\can-llm-ids.exe verify-export --checkpoint-dir artifacts/exported_adapters/local_qlora_001 --base-model Qwen/Qwen3.5-2B --load-in-4bit --max-shard-mb 40
```

## AutoDL / RTX 4090 24GB

建议将仓库、原始数据都放在 `/root/autodl-tmp` 数据盘。脚本将 Hugging Face、ModelScope、Torch、pip、构建临时目录和 `venv_can_ids` 全部置于 `${AUTODL_TMP_ROOT:-/root/autodl-tmp}`，避免耗尽 30GB 系统盘。默认路径不存在时回退到仓库 `.cache` 并提示；此时需确认仓库所在盘有足够空间。可显式指定其他数据盘路径。默认 HF 镜像为 `https://hf-mirror.com`，可通过 `HF_ENDPOINT` 覆盖。

脚本自动安装项目与缺失的 ModelScope。选择 Python >=3.12（必要时设 `PYTHON_BIN=/path/to/python3.12`）。`INSTALL_FAST_KERNELS=1` 可尝试安装 `causal-conv1d` 和 `flash-linear-attention` 加速 Gated DeltaNet；构建失败会警告并继续。正式配置 batch=8、累积 4 步，采用 bf16；实际显存占用仍取决于样本解释长度。

```bash
# HCRL Car-Hacking 单数据集三阶段训练及基线评测
WORKFLOW_MODE=single \
HCRL_SINGLE_INPUT=/root/autodl-tmp/datasets/Car-Hacking \
INSTALL_FAST_KERNELS=1 \
bash scripts/autodl_setup_and_train.sh

# Survival 下必须有 Sonata/、Soul/、Spark/ 三个独立车辆目录
WORKFLOW_MODE=lovo \
HCRL_SURVIVAL_DIR=/root/autodl-tmp/datasets/Survival \
HELD_OUT_VEHICLE=Spark \
bash scripts/autodl_setup_and_train.sh

# 默认 both：独立训练 single 与 LOVO 两个模型
HCRL_SINGLE_INPUT=/root/autodl-tmp/datasets/Car-Hacking \
HCRL_SURVIVAL_DIR=/root/autodl-tmp/datasets/Survival \
bash scripts/autodl_setup_and_train.sh

# 小模型合成数据链路检查，不下载 2B 权重
WORKFLOW_MODE=smoke bash scripts/autodl_setup_and_train.sh
```

`single/lovo/both` 缺少输入会报错；仅显式设置 `ALLOW_SYNTHETIC_FALLBACK=1` 才使用合成数据，不能将结果当作 HCRL 实测。显式提供但不存在的路径始终报错。`BASE_MODEL`、`MODEL_CONFIG`、`TRAIN_CONFIG` 可覆盖模型和配置；`RUN_ID_PREFIX` 默认为 `autodl_rtx4090`，脚本追加模式、UTC 时间和进程号，避免覆盖已有导出。`WORK_DATA_DIR` 默认在数据盘，若覆盖必须指定尚不存在的目录。更换留出车辆需重新训练一个独立模型。

LOVO 在 `$WORK_DATA_DIR/lovo_seen_Spark` 与 `$WORK_DATA_DIR/lovo_all` 分别准备数据，训练前检查 manifest 的车辆集合。前者只含 Sonata、Soul；后者含全部车辆，只用于 `eval-lovo`。每个 run 的导出位于 `artifacts/exported_adapters/<run_id>`，基线指标、训练记录、正常/A5 双路径解释样例位于 `artifacts/reports/<run_id>`。合成样例 `sample_infer.json`、`sample_infer_A5.json` 仅用于功能演示。

正式 YAML 的分片上限为 `41943039` 字节，即严格 **<40 MiB**（本文 MB 命令参数按 MiB 计算）。脚本执行 `verify-export --max-shard-mb 40`，并检查两个回传目录的所有文件均 <=45 MiB。`.gitattributes` 强制 shell 为 LF、PowerShell 为 CRLF，safetensors 按二进制同步。

默认 `AUTO_GIT_PUSH=0`，不执行 Git 写操作。需自动回传时，在上述命令前添加 `AUTO_GIT_PUSH=1 GIT_REMOTE=origin GIT_BRANCH=main`；先配置好 Git 身份与远端认证，确保当前分支就是目标分支且暂存区为空。脚本只暂存本次运行的导出和报告，提交说明包含 run IDs，随后推送。原始日志、模型缓存和基础权重不进入回传目录。推送失败时保留本地结果，不强推。

## Bash 自然语言问题与报文直接推理

更新 AutoDL 上的项目代码后，激活环境并指定已训练导出的 run ID。`--prompt` 添加自定义问题；`--input -` 从标准输入读取报文，可使用 here-document 直接粘贴：

```bash
cd /root/autodl-tmp/SuperSiily-B
source /root/autodl-tmp/venv_can_ids/bin/activate
export HF_HOME=/root/autodl-tmp/huggingface
export MODELSCOPE_CACHE=/root/autodl-tmp/modelscope
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
RUN_ID='替换为实际训练导出的run_id'

can-llm-ids infer \
  --checkpoint-dir "artifacts/exported_adapters/$RUN_ID" \
  --base-model Qwen/Qwen3.5-2B \
  --prompt '请判断这段报文是否异常，分析周期和载荷变化，在取证摘要中用中文说明依据及不确定性。' \
  --input - --format socketcan <<'CAN'
(0.000) can0 123#0102030405060708
(0.010) can0 123#0102030405060709
(0.020) can0 123#010203040506070A
(0.021) can0 123#FFFFFFFFFFFFFFFF
(0.030) can0 123#010203040506070B
CAN
```

上述片段仅演示输入格式，不预设正确攻击标签。建议提供真实连续的 64 帧；不足 64 帧支持补齐，超过 64 帧仅分析首个窗口并向 stderr 提示。无 `--calibrator` 时使用冷启动统计。每行必须包含时间戳、CAN ID 和有效载荷，问题通过 `--prompt` 单独传入。

smoke 导出应将 `--base-model Qwen/Qwen3.5-2B` 替换为 `--compact-qwen`，仅检查流程，不用于自然语言回答质量或检测精度评估。正式模型可以加 `--load-in-4bit` 节省显存（需安装 `pip install -e '.[quantization]'`）。

默认仍返回结构化告警 JSON，自定义问题的回答放在 `forensic_summary` 中；`raw_llm_explanation` 保留模型原始输出。检查 `used_fallback`：为 true 时，`alert` 是辅助 IDS 的回退结果，不应把它当成语言模型对问题的有效回答。希望生成协议说明时可加 `--task-type T2_protocol_semantic_explain`，阅读 `raw_llm_explanation`；自由文本不能解析成告警 JSON 时也会触发回退。

## Windows 拉取与现场推理

```powershell
git pull --ff-only
powershell.exe -ExecutionPolicy Bypass -File scripts/local_pull_and_verify.ps1 -SkipGitPull -RunId '<run_id>'
# 省略 RunId：选择 exported_adapters 中修改时间最新的目录
powershell.exe -ExecutionPolicy Bypass -File scripts/local_pull_and_verify.ps1
# 指定日志时只对该日志推理；否则展示正常窗口和 A5 隐蔽伪装
powershell.exe -ExecutionPolicy Bypass -File scripts/local_pull_and_verify.ps1 -SkipGitPull -RunId '<run_id>' -InputLog E:/logs/can.csv -Format csv
.\.venv\Scripts\can-llm-ids.exe infer --checkpoint-dir artifacts/exported_adapters/<run_id> --base-model Qwen/Qwen3.5-2B --load-in-4bit --input E:/logs/can.csv --format csv
.\.venv\Scripts\can-llm-ids.exe infer --checkpoint-dir artifacts/exported_adapters/<run_id> --base-model Qwen/Qwen3.5-2B --load-in-4bit --synthetic-demo --attack A5
```

拉取脚本默认对真实模型启用 4-bit，使用仓库 `.venv` 的 CLI，显示 JSON/Markdown 报告，再执行推理。compact 导出必须加 `-CompactQwen`；从 PowerShell 直接调用脚本可传 `-LoadIn4Bit:$false` 关闭量化。`verified: true` 表示导出完整且可恢复；推理 JSON 中的 `alert`、`used_llm`、`used_fallback` 应结合基准报告解读，不能把链路验证等同于检测精度验收。
