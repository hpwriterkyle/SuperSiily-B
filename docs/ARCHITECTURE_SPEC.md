# SuperSiily-B (`CAN-Qwen3.5-IDS`) 系统架构与接口契约规范

> 本文档由 **Gemini Leader** 制定，作为本地模型实现、单元测试验收及 AutoDL RTX 4090 云端训练与 Git 回传的唯一架构与接口基准。

---

## 1. 系统目标与总体指标契约

1. **多模态理解与解释**：通过 **4 层双向注意力多模态头**（`CANBridgeHead`）将原始 CAN 报文窗口映射至 `Qwen/Qwen3.5-2B`（`hidden_size = 2048`）语义空间，在不依赖提示词明文十六进制报文的纯多模态输入下，准确解释总线通信模式、周期规律、载荷字段角色（存活计数器/校验位/状态位/连续物理传感器曲线/UDS诊断）及物理信号语义（挂载 DBC 时）。
2. **入侵报警、取证解释与帧级定位**：输出结构化告警 JSON 与自然语言取证分析，精确定位到窗口内具体异常报文帧序号 `0..63` 及目标仲裁 ID。
3. **单一数据集检出率**：同车测试集（HCRL Car-Hacking / Survival 单车切分）窗口级 `F1 >= 0.990`，追平主流深度学习方法（`1D-ResCNN-BiLSTM` / `CAN-Transformer`）。
4. **未见车辆跨车型检出率**：跨车留一法（LOVO，如 Sonata+Soul 训练 -> Spark 零样本测试）`ROC-AUC >= 0.85`、攻击 `F1` 显著高于纯随机猜测基线（并在单元测试与评测报告中显式输出纯随机解析值与实测值对比）。

---

## 2. 模块划分与目录结构

```text
e:\save\llms\SuperSiily-B\
├── pyproject.toml
├── README.md
├── docs/
│   ├── ARCHITECTURE_SPEC.md        # 本架构与接口规范 (Gemini 制定)
│   └── DATA_CONSTRUCTION_SPEC.md   # 训练数据构造与防崩溃严谨规范 (Gemini 制定)
├── configs/
│   ├── model_qwen35_2b.yaml        # 模型结构超参数 (W=64, 4层双向注意力, d_can=512, d_llm=2048)
│   ├── local_debug_8gb.yaml        # 本机 RTX 4060 8GB 冒烟/QLoRA 调试配置
│   └── autodl_rtx4090_24gb.yaml    # AutoDL RTX 4090 24GB bf16 高吞吐三阶段训练配置
├── src/can_llm_ids/
│   ├── __init__.py
│   ├── schema.py                   # CANFrame, CANWindow, WindowAnnotation, AlertOutput 数据契约
│   ├── data/
│   │   ├── parsers.py              # HCRL Car-Hacking, HCRL Survival, ROAD, 通用 CSV/ASC 及轻量 DBC 解析
│   │   ├── splitter.py             # 按时间块严格切分 (含边界 Guard Gap 防重叠滑窗泄漏)
│   │   ├── augmentations.py        # 同步标签的 ID 随机置换、时钟缩放、5类合成攻击与反事实双胞胎生成
│   │   └── dataset.py              # PyTorch Dataset, StratifiedSampler 与多模态 Collator
│   ├── features/
│   │   ├── calibrator.py           # OnlineVehicleCalibrator (前5s无标签正常流量统计, 零未来泄漏)
│   │   └── tokenizer.py            # CANFrameTokenizer (双视图数值特征 + Hex Nibble 分解, 严格防 NaN/Inf)
│   ├── explainer/
│   │   ├── forensics.py            # GroundTruthExplainer 确定性协议/信号/异常证据提取器
│   │   └── task_factory.py         # Stage 1 预对齐任务 + Stage 2/3 八大指令任务与损失权重掩码生成
│   ├── models/
│   │   ├── can_bridge.py           # 4层双向注意力编码器 (含相对Δt与同ID相等偏置) + AuxIDSHead + Projector
│   │   ├── qwen_multimodal.py      # Qwen3.5-2B 视觉塔裁剪、特殊Token注入、1D M-RoPE [3,B,L] 与快慢双路封装
│   │   ├── checkpoint_io.py        # <45MB 分片 safetensors 导出/加载器 (专供 Git 跨端回传，规避100MB限制)
│   │   └── baselines.py            # RandomBaseline, StatEntropyIDS, ResCNNBiLSTMIDS, PureCANTransformerIDS
│   ├── training/
│   │   ├── losses.py               # 加权因果 LM Loss + 窗口 BCE + 逐帧掩码 Focal Loss
│   │   └── trainer.py              # Stage 1 / Stage 2 / Stage 3 训练循环、梯度裁剪、混合精度与断点保存
│   ├── evaluation/
│   │   ├── metrics.py              # Window F1/AUC/FPR, Frame IoU/F1, JSON 合法率, 解释数值一致性核验
│   │   └── benchmark_runner.py     # 单车 SOTA 评测与跨车 LOVO (0s冷启动 vs 5s无标签校准) 自动化跑分
│   └── cli/
│       └── main.py                 # Typer/Argparse CLI: prepare-data / train / eval / infer / export-git
├── scripts/
│   ├── autodl_setup_and_train.sh   # AutoDL RTX 4090 一键环境配置、数据准备、三阶段训练与 Git 回传脚本
│   └── local_pull_and_verify.ps1   # 本机一键 git pull 回传权重并执行本地推理与指标核验脚本
└── tests/                          # 全套单元与集成测试
```

---

## 3. 核心模型张量与接口契约

### 3.1 `CANFrameTokenizer` 输出契约
输入长度为 $W=64$ 的窗口（不足 64 帧右侧 Padding，附 `frame_mask: BoolTensor[B, W]`）：
- **连续数值特征张量** `cont_feats: FloatTensor[B, W, D_cont]`（保证 `torch.isfinite(cont_feats).all() == True`）
- **离散特征张量**：
  - `id_nibbles: LongTensor[B, W, 8]`（29-bit ID 拆分为 8 个十六进制半字节 `0..15`，使未见 ID 具备可组合十六进制读出能力）
  - `local_slot_id: LongTensor[B, W]`（窗口内按首次出现顺序重映射为 `0..63`）
  - `dlc: LongTensor[B, W]`（`0..8`）
  - `payload_bytes: LongTensor[B, W, 8]`（`0..255`，超出 `dlc` 位置填 `256`）
  - `payload_bits: FloatTensor[B, W, 64]`（64 个比特位 `0.0/1.0`，超出 `dlc` 位置填 `0.0`）
- **成对关系输入**：
  - `timestamps: FloatTensor[B, W]`（窗口内相对起始帧秒数 $t_i - t_0 \ge 0$）
  - `raw_can_ids: LongTensor[B, W]`（**仅用于构造布尔相等矩阵 `(raw_can_ids[:,:,None] == raw_can_ids[:,None,:])`**，绝不送入闭集词表 Embedding！）

### 3.2 `CANBridgeHead`（严格 4 层双向注意力）契约
1. **`FrameStem`**: 将上述双视图特征融合并加上可学习帧序号位置编码 `pos_emb[0..63]`，输出 `x: Tensor[B, W, 512]`；在序列头部拼接可学习 `[CAN_CLS]` 得到 `Tensor[B, 1 + W, 512]`。
2. **`BidirectionalCANEncoder` (`num_layers = 4`)**:
   - 每层包含：`RMSNorm -> BidirectionalRelationalMHA(d=512, heads=8, head_dim=64) -> Residual -> RMSNorm -> SwiGLU(512, 1536) -> Residual`。
   - **双向注意力掩码**：非因果双向可见，仅屏蔽右侧无效 `~frame_mask` 填充帧。
   - **成对关系注意力偏置**（作用于帧间 $1..W \times 1..W$ 子块）：
     $$B_{b, h, i, j} = W_{\text{time}, h}\,\psi\big(\log_{10}(|t_{b,i} - t_{b,j}| + 10^{-5})\big) + \beta_{h} \cdot \mathbb{I}[\text{id}_{b,i} = \text{id}_{b,j}]$$
     其中 $\psi(\cdot)$ 为 16 个对数时间高斯基函数（RBF Kernel）展开，跨所有车型完全平移不变。
3. **`AuxIDSHead`**:
   - 输入 `h_cls: [B, 512]` 与 `h_frames: [B, W, 512]`；
   - 输出 `win_logit: [B]`、`attack_type_logits: [B, 6]`（`Normal, DoS, Fuzzy, Spoofing, Replay, Masquerade`）以及逐帧异常对数几率 `frame_logits: [B, W]`。
4. **`CANToQwenProjector`**:
   - 通过两层 SwiGLU-MLP + RMSNorm 将 `[B, 1+W, 512]` 映射至 `[B, 1+W, d_llm]`（`Qwen3.5-2B` 下 `d_llm = 2048`）；
   - 叠加冻结或微调缩放的**帧号文本锚定嵌入** `alpha * anchor_embeds[0..W]`（由宿主 Tokenizer 编码 `"CLS"`, `"#00"`, ..., `"#63"` 平均池化初始化）与基于 `sigmoid(frame_logits).detach()`（可配置是否截断梯度）的软异常提示向量 `CueMLP([p_i, win_p])`，提升 LLM 帧号定位锐度。

### 3.3 `Qwen3.5-2B` 多模态封装契约 (`CANQwenModel`)
- 支持加载真实 `Qwen/Qwen3.5-2B`（`Qwen3_5ForConditionalGeneration`）或测试用轻量 `Qwen3_5Config(hidden_size=256, num_hidden_layers=4, ...)`（确保单元测试无需联网下载 4GB 权重也能 100% 走通真实 `Qwen3_5ForConditionalGeneration` 代码路径！）。
- **裁剪闲置视觉塔**：若 `hasattr(qwen.model, "visual")` 且 `qwen.model.visual is not None`，将其置为 `None` 并释放显存。
- **特殊 Token 注册**：注册 `<|can_start|>`, `<|can_cls|>`, `<|can_frame|>`, `<|can_end|>` 并调用 `resize_token_embeddings`（新扩充行以已有词向量均值初始化，避免随机大范数梯度冲击）。
- **`inputs_embeds` 零偏移替换**：
  - 文本序列在分词阶段已精确包含 1 个 `<|can_cls|>` 与 $W=64$ 个 `<|can_frame|>`；
  - 校验每条样本中 `(input_ids == can_cls_id).sum() == 1` 且 `(input_ids == can_frame_id).sum() == W`；
  - 用 `projected_can_tokens`（转为与主干一致的 `dtype`）原位替换对应位置。
- **1D M-RoPE 显式构造**：
  - 根据 `attention_mask` 构造一维有效位置索引 `pos_1d = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)`；
  - 扩展为 `position_ids = pos_1d.unsqueeze(0).expand(3, B, L).contiguous()` 传入 `qwen.model.language_model(...)` + `qwen.lm_head(...)`，完美适配训练右侧 Padding 与推理左侧 Padding。

---

## 4. AutoDL RTX 4090 训练与 Git 回传协议

为避免 Git 推送超过 100MB 单文件限制（GitHub 硬限制 100MB、Gitee 50~100MB）：
1. **禁止保存完整 4GB 底座权重到 Git**：底座 `Qwen/Qwen3.5-2B` 在 AutoDL 与本地均通过 HuggingFace / ModelScope 独立加载（支持 `HF_ENDPOINT=https://hf-mirror.com` 及 ModelScope 自动回退）。
2. **分片轻量导出器 (`checkpoint_io.py`)**：
   - 仅导出可训练增量权重：`can_bridge`（~12M 参数，`bf16` 约 24MB）+ `lora_adapter`（~18M 参数，`bf16` 约 36MB）+ `tokenizer_added_tokens.json` + `calibration_thresholds.json`；
   - 自动按 **`max_shard_size = "40MB"`** 切分为标准 `safetensors` 分片（如 `model-00001-of-00002.safetensors`），任意 Git 托管平台无需 Git LFS 即可稳定 `git push` / `git pull`！
3. **云端回传内容清单**（写入 `artifacts/exported_adapters/<run_id>/` 与 `artifacts/reports/<run_id>/`）：
   - 分片权重、训练 Loss/LR 曲线 JSON、单车 SOTA 与跨车 LOVO 完整评测 JSON/Markdown 报告、典型样本 LLM 报文解释与定位样例。
