# SuperSiily-B 训练数据构造与多模态监督严谨规范 (`DATA_CONSTRUCTION_SPEC.md`)

> **制定者：Gemini Leader**（遵循用户指令：*“训练的数据构造部分应先由 Gemini 创意，再交给 GPT，此处需严谨处理以保证训练正常”*）。
> **执行约束**：Codex Worker 在实现 `src/can_llm_ids/data/`、`features/`、`explainer/` 及 `training/losses.py` 时，必须逐条落实本规范中的数学定义、边界防护、反事实创意构造与单元测试不变量，严禁简化或跳过校验。

---

## 1. 多模态 LLM 训练最易翻车的 6 大隐患与硬性防护准则

### 隐患 1：模态捷径泄漏（Modality Bypass / Text Shortcut）
- **现象**：如果在 User Prompt 中直接拼接原始十六进制帧列表（如 `0.001s 0x316 05 21 ...`），2B 语言模型会直接从文本 Token 走捷径做字符串匹配，导致 4 层双向注意力头梯度接近零，多模态对齐彻底失效。
- **硬性准则**：
  1. 在全部核心多模态训练样本中，User Prompt **严禁包含当前窗口逐帧时间戳或逐帧十六进制载荷文本**，仅允许放置 `<|can_start|><|can_cls|><|can_frame|>...x64...<|can_end|>` 占位符 + 自然语言指令（以及在 `T3_dbc_grounded_explain` 任务中附带静态车型 DBC 信号定义表，不含实时帧数据）。
  2. **十六进制 ID 可组合读出机制**：为使模型在从未见过的车型上仍能用文本准确报出被攻击的十六进制 ID（如 `"0x18E"`），`CANFrameTokenizer` 必须将 29-bit 仲裁 ID 拆解为 **8 个十六进制半字节（Hex Nibbles `0..15`）** 输入多模态头；同时在 Stage 1 加入专门的 **Hex-ID & 周期读出预对齐任务**。由于 `0..F` 共 16 个半字节在任意训练车型上均高频出现，模型可习得跨车型通用的组合式十六进制读出能力！

### 隐患 2：ID 记忆导致未见车辆泛化崩溃
- **现象**：训练集中攻击集中在固定几个 ID（例如 HCRL Car-Hacking 永远攻击 `0x000`, `0x316`, `0x43F`），模型退化为死记这几个 ID。
- **硬性准则（同步标签的保序/随机 ID 置换增强 `SyncedIDPermutation`）**：
  - 在训练期对每个窗口以概率 $p_{\text{perm}} = 0.65$ 执行仲裁 ID 双射置换 $\pi: \mathcal{I} \to \mathcal{I}$：
    - **协议锚点保护**：若为 DoS 最高优先级抢占帧（`0x000`），以 $0.5$ 概率保持 `0x000`、以 $0.5$ 概率映射至高优先级极低频段 `0x001 ~ 0x00F`；若为标准 UDS 诊断帧（`0x7DF`, `0x7E0 ~ 0x7EF`），仅在诊断网段内部置换或保持不变；其余普通 ECU ID 在 `0x010 ~ 0x7CF` 之间无碰撞随机重映射！
    - **标签严格同步**：置换发生后，多模态输入的 `id_nibbles`、`raw_can_ids`、可选 DBC 上下文中的 ID 以及 Assistant 目标输出 JSON / 解释文本中的 `target_can_ids` **必须同步替换为置换后的新十六进制字符串 $\pi(\text{id})$**！
  - 同时以概率 $p_{\text{clock}} = 0.5$ 对整窗时间戳施加全局总线速率缩放 $t_i \leftarrow \kappa \cdot t_i, \; \kappa \sim \text{Uniform}(0.75, 1.35)$（同步缩放校准器中的均值/标准差与解释文本中的毫秒周期描述）。

### 隐患 3：数值异常（`NaN` / `Inf`）导致半精度梯度爆炸
- **现象**：实车日志存在同时间戳并发帧（$\Delta t = 0$）、微秒级乱序（$\Delta t < 0$）、晶振极稳导致 $\hat{\sigma}_{\text{id}} = 0$、短帧 `DLC < 8` 缺失字节等，在 `bf16` 下一步即产生 `NaN` 毁掉整个训练。
- **硬性数学公式与裁剪准则**：
  1. 窗口时间单调化与裁剪：$\Delta t_i = \text{clip}(t_i - t_{i-1}, 0.0, 10.0)$，对数时间特征统一采用 $\log_{10}(\Delta t + 10^{-5})$（值域稳定在 $[-5, 1]$）。
  2. 同 ID 前驱缺失掩码：定义 `has_prev_id[i] ∈ {0, 1}`。当某 ID 在当前上下文首次出现（`has_prev_id[i] == 0`）时，强制令 $\Delta t_i^{(\text{id})} = 0, \; r_i^{(\text{id})} = 0, \; z_i^{(\text{id})} = 0, \; \Delta \mathbf{b}_i = \mathbf{0}$，绝不允许除以 0 或填入未定义值。
  3. 标准差下界保护：
     $$\tilde{\sigma}_{\text{id}} = \max\big(\hat{\sigma}_{\text{id}}, \; 0.05 \cdot \hat{\mu}_{\text{id}}, \; 1.0 \times 10^{-4}\big)$$
     且强制裁剪：
     $$r_i^{(\text{id})} = \text{clip}\left(\log_{10}\frac{\Delta t_i^{(\text{id})} + 10^{-5}}{\hat{\mu}_{\text{id}} + 10^{-5}}, \; -6.0, \; +6.0\right), \quad z_i^{(\text{id})} = \text{clip}\left(\frac{\Delta t_i^{(\text{id})} - \hat{\mu}_{\text{id}}}{\tilde{\sigma}_{\text{id}}}, \; -15.0, \; +15.0\right)$$
  4. 短帧字节保护：当 $k \ge \text{dlc}_i$ 时，`payload_bytes[i, k] = 256`（专用 PAD 索引），64-bit 平面对应 8 位填 `0.0`，计算同 ID 汉明距离与字节差时仅在 `min(dlc_i, dlc_prev)` 有效字节内归一化（若有效字节为 0，差值记为 `0.0`）。
  5. **强制断言**：`CANFrameTokenizer.encode_window` 返回前必须执行 `assert np.isfinite(cont_feats).all()`。

### 隐患 4：序列拼接错位与 Prompt 标签未屏蔽
- **硬性准则**：
  1. 分词阶段即写入完整序列 `<|can_start|><|can_cls|>` + `<|can_frame|>` $\times 64$ + `<|can_end|>`，严禁在 `forward` 内部动态增删序列长度。
  2. `labels` 构造采用精确 Token 切片（而非易受分词合并影响的全文重分词匹配）：分别对 `prompt_prefix`（直到 `<|im_start|>assistant\n` 结束）和 `assistant_target + <|im_end|>\n` 独立编码后拼接：
     - `prompt_ids` 段对应 `labels = -100`、`loss_weights = 0.0`；
     - `target_ids` 段对应 `labels = target_ids`；
     - 右侧 Padding 段对应 `labels = -100`、`attention_mask = 0`、`loss_weights = 0.0`。
  3. **关键字段 Token 加权（`loss_weights`）**：对 `assistant_target` 进行字符区间定位（利用 Tokenizer `return_offsets_mapping=True`），凡落入 `"alert"`, `"attack_type"`, `"anomalous_frame_indices"`, `"target_can_ids"` 键值区间的 Token，赋予 **`loss_weight = 3.0`**；其余自然语言解释 Token 赋予 **`loss_weight = 1.0`**。这保证定位帧号与告警布尔值拥有最高梯度优先级，绝不被冗长解释文本稀释！

### 隐患 5：重叠滑窗与校准器未来数据泄漏
- **硬性准则**：
  1. 先对每条连续采集日志按时间轴切分为互不重叠的大段（`Train 70% / Val 15% / Test 15%`），并在切分交界处丢弃至少 `W = 64` 帧的安全隔离带（Guard Gap），**之后**再在各段内部独立滑窗！
  2. `OnlineVehicleCalibrator` 仅允许使用一段日志起始的前 `5.0s` 纯正常流量拟合基线（若测试集日志起始即含攻击，则从同车型独立正常怠速/行驶前导段提取 5s 无标签校准统计；同时必须提供 `uncalibrated_cold_start` 模式以备完全无前导段场景）。

### 隐患 6：模板单一导致语言退化或过拟合固定句式
- **硬性准则**：每类任务必须配备不少于 6 种不同问法（涵盖中文安全分析口吻、简明车载网关指令口吻、英文工程口吻），且解释文本由**确定性事实图谱（`WindowFactGraph`）**驱动多变体句式渲染，所有数值（周期 ms、偏离百分比、帧号、字节索引、熵值）均来自当前窗口真实计算结果，零编造、零幻觉。

---

## 2. Gemini 创意核心：反事实双胞胎生成与八大多模态任务体系

为了让 4 层双向注意力头真正学透 CAN 总线的“物理与协议因果律”，我们设计 **反事实双胞胎对（Counterfactual Twins）** + **两阶段 11 子任务课程**：

### 2.1 反事实双胞胎引擎 (`CounterfactualTwinEngine`)
针对任意一段真实正常窗口 $W^{(0)}$（64 帧），成对构造两类微创反事实样本：

1. **微创恶意双胞胎 $W^{(+)}$（Minimal-Edit Attack Twin）**：
   保持其余 58~63 帧分毫不差，仅对 $1\sim 6$ 帧实施以下 5 种高仿真协议级攻击之一：
   - **A1 相位分裂注入（Phase-Split Injection）**：选定某周期 ID（周期 $T$），在两帧合法报文之间 $\delta \in [0.05T, 0.45T]$ 处插入伪造帧（原 ECU 仍在 $T$ 处正常发帧，形成双向相位夹击特征）。
   - **A2 仲裁洪泛抢占（Priority DoS Burst）**：注入突发 `0x000`（或极高优先级 ID）密集帧簇（间隔 $0.1\sim 0.5\text{ms}$），并顺延挤压后续合法帧时间戳（模拟真实 CAN 仲裁延迟）。
   - **A3 随机/半随机模糊（Bitmask-Breaking Fuzzing）**：注入随机未见 ID 或对既有 ID 破坏其常值保留比特位（Constant Bitmask Violation）及高熵随机载荷。
   - **A4 重放与计数器断裂（Replay / Alive-Counter Break）**：截取历史合法载荷原样重放，时间上看似合理或轻微偏移，但打断了该 ID 某半字节的 `mod 16` 递增存活计数器序列！
   - **A5 同周期隐蔽伪装（In-Period Stealthy Masquerade）**：**完全不插入额外帧、不改变时间戳 $\Delta t_i^{(\text{id})} \approx \hat{\mu}_{\text{id}}$**（模拟原 ECU 被 Bus-Off 挂起后攻击者接管周期发送），仅将某连续变化的 16-bit 传感器曲线突变为违背物理变化率上限的阶跃值，或翻转常值状态位！——*专门攻克 ROAD 等高隐蔽数据集痛点！*

2. **微创良性瞬态双胞胎 $W^{(-)}$（Hard-Benign Physical Transient Twin）**：
   防止模型一看到载荷变化就误报！在完全保持周期 $T_{\text{id}}$、保持常值保留位不变、保持存活计数器严格 `+1 mod 16` 递增的前提下，对连续信号字段施加符合车辆动力学斜率的加速/制动斜坡（Ramp）或合法挡位状态切换，甚至插入合法的 `0x7DF -> 0x7E8` UDS `0x01/0x22` 诊断问答对，标签严格标为 **`alert: false`**！

---

### 2.2 Stage 1 预对齐三子任务（冻结 Qwen3.5-2B，训练多模态头）
- **`S1_A` 窗口通信画像对齐**：输出窗口总帧率、活跃 ID 数量、主导高频 ID 十六进制列表及其平均周期（ms）。
- **`S1_B` 报文载荷结构角色识别**：识别指定高频 ID 各字节属于 `constant_padding`、`rolling_counter`、`checksum_like`、`discrete_flag` 还是 `continuous_sensor`。
- **`S1_C` 帧级位置-ID 锚定问答**：随机抽问窗口内 3 个帧序号（如 `#05, #27, #59`），要求模型报出它们的十六进制 ID 与相对上一同 ID 帧的周期状态（正常/缩短/首次出现），强制打通 `64 软 Token <-> 帧号 #00..#63 <-> Hex Nibbles` 的精确映射电路！

---

### 2.3 Stage 2 & Stage 3 八大后训练指令任务配比

| 任务代号 | 采样占比 | 任务目标与创意设计 | 输出形态 |
| :--- | :---: | :--- | :--- |
| **`T1_detect_localize_json`** | 30% | **主干 IDS 告警、分类、帧级定位与取证摘要**（覆盖真实数据集攻击 + A1~A5 合成攻击 + 正常样本） | 标准结构化 JSON（含 `alert`, `severity`, `attack_type`, `anomalous_frame_indices`, `target_can_ids`, `forensic_summary`） |
| **`T2_protocol_semantic_explain`** | 15% | **纯多模态 CAN 报文流理解与协议语义解释**（零 DBC 下剖析周期梯队、负载率、存活计数器、连续物理量趋势及 UDS 会话） | 结构化 Markdown 协议语义解析报告 |
| **`T3_dbc_grounded_explain`** | 10% | **挂载 DBC 片段的物理语义解释与物理越界告警**（自动兼容真实 DBC 或按信号原型生成的虚拟 DBC 字典，训练 RAG-DBC 能力） | 结合物理量名称（如转速/车速/转向角/制动压力）的语义解释与告警 |
| **`T4_frame_pointer_forensics`** | 12% | **单帧/双帧对比精准追问 QA**（如*“对比同属 ID 0x316 的第 #18 帧与第 #19 帧，哪一帧是攻击者注入的？请给出双向时序与字节证据”*） | 针对指定帧号的精细对比推理 |
| **`T5_hard_benign_transient`** | 10% | **高动态良性工况防误报专训**（急加减速斜坡、换挡跳变、UDS 合法诊断请求响应），要求给出*“为何虽有载荷变化但判定为正常”*的证据 | JSON (`"alert": false`) + 正常动力学/计数器连续性解释 |
| **`T6_stealth_masquerade`** | 10% | **同周期隐蔽篡改专训（A5）**：训练模型在 $\Delta t$ 完全正常时依靠计数器断裂、常值位违例与信号斜率突变揪出伪装帧 | JSON (`"alert": true`, `"attack_type": "Masquerade"`) + 载荷结构违例定位 |
| **`T7_unseen_vehicle_audit`** | 8% | **强制匿名/置换新车型零样本安全审计**：100% 启用 ID 置换 + 时钟缩放 + 混合 `0s冷启动/5s校准`，专攻跨车留一法泛化 | 标准结构化 JSON |
| **`T8_fast_soc_alert`** | 5% | **低延迟极简车端告警模式**（仅输出核心 JSON 不含长篇分析，适配车云协同高吞吐场景） | 紧凑单行 JSON（`< 60` Tokens） |

---

## 3. 数据管线强制验收单元测试清单 (`tests/test_data_construction.py`)

Codex 实现完数据构造模块后，必须通过以下 6 项自动化断言测试才允许进入模型训练阶段：

1. **零 `NaN/Inf` 极限压力测试**：构造含 $\Delta t = 0$、$\Delta t = -0.002$、`DLC = 0`、`DLC = 3`、全零载荷、单帧孤立 ID、零方差周期的极端窗口，断言所有连续特征、注意力偏置与 Loss 均为有限浮点数。
2. **软 Token 与 Label 掩码零错位测试**：断言每条样本 `<|can_cls|>` 恰好 1 个、`<|can_frame|>` 恰好 64 个；所有 Prompt 与 `<|can_*|>` 位置的 `labels == -100`；`anomalous_frame_indices` 对应 Token 的 `loss_weights == 3.0`。
3. **无文本捷径审计测试**：扫描 `T1, T2, T4, T5, T6, T7, T8` 生成的所有 User Prompt 字符串，正则断言其中不出现窗口内具体帧的时间戳序列或 8 字节十六进制载荷串。
4. **同步 ID 置换一致性测试**：对任意攻击样本执行 `SyncedIDPermutation`，断言 JSON 标签中的 `target_can_ids` 与 `id_nibbles` 还原出的十六进制 ID 100% 一致，且时序比值特征 $r_i^{(\text{id})}, z_i^{(\text{id})}$ 及同 ID 相等矩阵 $\mathbb{I}[\text{id}_i = \text{id}_j]$ **保持逐元素严格不变**！
5. **防泄漏切分测试**：断言 `Train / Val / Test` 任意两个窗口之间的原始帧全局索引差 $\ge 1$（且跨段间隔 $\ge 64$ 帧），无任何重叠帧。
6. **校准器零未来泄漏测试**：断言 `OnlineVehicleCalibrator` 的统计量在修改测试窗口后续攻击帧时保持完全不变。
