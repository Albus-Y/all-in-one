# All-In-One 30 FPS Task-Aware Activation 实施记录与规划补充

## 1. 文档定位

本文记录 `All-In-One 30 FPS Task-Aware Activation` 改造在实际代码中的落地方式，并对原项目规划书进行修正与补充。它重点回答以下问题：

- 实际修改了哪些文件；
- 100 FPS 原始推理如何保持不变；
- 30 FPS 输出如何生成；
- 文件、元数据和缓存如何兼容旧版本；
- 原规划中哪些地方需要加强；
- 已完成哪些单元验证与真实音频验收，以及这些结果的适用边界。

## 2. 实际开发基线

- Fork：`https://github.com/Albus-Y/all-in-one.git`
- 基线提交：`18e7890 Add CHANGELOG.md`
- 开发分支：`feat/30fps-task-aware-activations`
- 服务器目录：`/opt/data/private/ChoreoGraph/Module1_music/third_party/all-in-one-albus-y`
- 原官方子模块 `third_party/all-in-one` 保持不变。

本次没有修改、安装或重建 Python 环境，也没有修改模型权重、模型结构、采样率、hop size、频谱 FPS 或 DBN FPS。

## 3. 最终接口

### 3.1 向后兼容的 100 FPS 输出

```bash
allin1 --activ input.wav
```

输出仍为：

```text
input.json
input.activ.npz
```

NPZ 仍只包含：

```text
beat
downbeat
segment
label
```

这些数组仍是官方 sigmoid/softmax 的 100 FPS 原始 activation。

### 3.2 新增的任务感知 30 FPS 输出

```bash
allin1 --activ --activ-fps 30 input.wav
```

输出为：

```text
input.json
input.activ.30fps.npz
```

NPZ 包含：

```text
time
beat
downbeat
segment
label
```

### 3.3 自定义事件宽度

```bash
allin1 \
  --activ \
  --activ-fps 30 \
  --event-sigma-ms 16.667 \
  input.wav
```

Python API 对应为：

```python
result = allin1.analyze(
  paths='input.wav',
  include_activations=True,
  activation_fps=30,
  event_sigma_ms=16.667,
)
```

## 4. 实际数据流

实际实现把改造放在官方推理和官方后处理之后：

```text
100 FPS spectrogram
  -> 官方神经网络
  -> 官方 beat/downbeat DBN 与段落后处理
  -> 100 FPS raw activation
  -> 任务感知导出层
  -> 目标 FPS activation
```

源 activation 帧数为 $T_{100}$ 时，持续时间按下面的公式解释：

$$
D = \frac{T_{100}}{100}
$$

目标 FPS 为 $f$ 时，输出帧数为：

$$
T_f = \left\lceil Df \right\rceil
$$

显式时间轴为：

$$
t_j = \frac{j}{f}, \quad j=0,1,\ldots,T_f-1
$$

终点 $D$ 不额外生成一帧，因此整 10 秒、30 FPS 的输出恰好为 300 帧。

## 5. 各通道的落地算法

### 5.1 Beat、Downbeat 与 Segment

这三个通道不直接对原始 sigmoid 曲线做抽帧或平均池化，而是使用最终后处理事件的秒数重新栅格化。

对事件集合 $\{\tau_k\}$，目标帧 $j$ 的值为：

$$
A_j = \max_k \exp\left(-\frac{(t_j-\tau_k)^2}{2\sigma^2}\right)
$$

实现细节：

- `beat` 使用最终 DBN beat 秒数；
- `downbeat` 使用最终 DBN downbeat 秒数；
- `segment` 使用最终 `Segment.start`，排除 0 秒和音频终点；
- 多个事件重叠时取最大值，保证输出不超过 1；
- 高斯计算截断在默认 $4\sigma$ 半径内，避免对每个事件扫描整首歌；
- 默认 $\sigma=0.5/f$，也可由 `event_sigma_ms` 覆盖；
- 非有限值、负时间和不在音频区间内的事件会被忽略。

### 5.2 Label

`label` 始终保留十维 softmax 概率，不先做 `argmax`。源帧被视为 100 FPS 的分段常数区间，第 $j$ 个目标区间为：

$$
I_j = \left[\frac{j}{f}, \min\left(\frac{j+1}{f},D\right)\right)
$$

每个类别的目标值按精确区间重叠面积求平均：

$$
L_{c,j} = \frac{1}{|I_j|}\int_{I_j} P(c\mid t)\,dt
$$

实现使用累计面积加目标边界插值，不依赖 $100/f$ 为整数。完成后逐帧重新归一化。若某帧十类之和接近 0，则回退为十类均匀分布，避免产生 NaN。

## 6. 文件级改造

| 文件 | 实际职责 |
| --- | --- |
| `src/allin1/postprocessing/activation_resampling.py` | 新增 FPS 校验、时间轴、高斯事件栅格化、区间加权平均、标签归一化和统一重采样入口 |
| `src/allin1/postprocessing/__init__.py` | 导出任务感知重采样入口 |
| `src/allin1/helpers.py` | 在 `run_inference()` 中分流 100 FPS 原始输出与低 FPS 任务感知输出；按 FPS 命名 NPZ；写入元数据 |
| `src/allin1/analyze.py` | 增加 Python API 参数、参数校验、推理参数传递和结果完整性判断 |
| `src/allin1/cli.py` | 增加 `--activ-fps` 与 `--event-sigma-ms`，校验参数依赖关系 |
| `src/allin1/typings.py` | 为 `AnalysisResult` 增加 `activation_info`，按 JSON 中的文件名加载 NPZ，并兼容旧结果 |
| `README.md` | 补充 100 FPS/低 FPS 两种语义、CLI、Python API、文件名和加载方法 |
| `CHANGELOG.md` | 记录新增能力、缓存修复和兼容性 |
| `tests/test_activation_*.py` | 覆盖重采样、推理分流、CLI、I/O、缓存和旧格式兼容 |

`utils.py` 的 `load_result()` 不需要改变签名；实际文件选择逻辑集中在 `AnalysisResult.from_json()`，避免相同逻辑分散在两个位置。

## 7. 对原规划书的修改与补充

### 7.1 缓存判断不能只检查目标 NPZ 是否存在

原规划建议在缓存判断中检查 JSON 和指定 FPS 的 NPZ。实际实现进一步要求：

1. JSON 存在且可解析；
2. 指定 FPS 的 NPZ 存在；
3. `activation_info.fps` 与请求 FPS 一致；
4. `activation_info.file` 与预期文件名一致；
5. 低 FPS 输出的 `event_sigma_seconds` 与本次请求一致；
6. 请求 embedding 时 `.embed.npy` 也必须存在。

原因是同一目录可能同时保留 100 FPS 和 30 FPS NPZ，但 JSON 只能指向当前有效的一份 activation。只看文件存在会在切换 FPS 或 sigma 时加载错误文件。

旧 JSON 没有 `activation_info` 时，仅允许按旧规则把它视为完整的 100 FPS 结果；不能把它误认为 30 FPS 结果。

### 7.2 自定义 sigma 也是缓存身份的一部分

同一个 `input.activ.30fps.npz` 文件名可能由不同 `event_sigma_ms` 生成。因此缓存完整性必须比较元数据中的实际 sigma。请求参数改变时，即使文件存在也要重新计算。

### 7.3 修复仅加载缓存时的清理变量问题

原 `analyze()` 只有在存在待分析音频时才定义 `demix_paths` 和 `spec_paths`，但后续清理逻辑无条件访问这两个变量。实际改造把它们预先初始化为空列表，保证全部结果都从缓存加载时不会触发未定义变量错误。

### 7.4 增加输入与数值健壮性

除原规划中的正数与降采样检查外，实际实现还补充了：

- FPS 必须是整数，布尔值不视为合法 FPS；
- duration、sigma 和 truncate sigma 必须是有限值；
- activation 不能为空，各通道时间长度必须一致；
- `label` 必须为十类且只含有限值；
- 零和标签帧采用均匀分布回退；
- NPZ 加载使用上下文管理器及时关闭文件。

### 7.5 不新增测试依赖

服务器现有 `allin1` 环境没有 `pytest`。为遵守“不修改环境”的项目约束，新增测试使用 Python 标准库 `unittest`，没有修改 `pyproject.toml`，也没有安装任何新依赖。

### 7.6 100 FPS 文件不新增 `time` 数组

为保持二进制接口兼容，官方 100 FPS `.activ.npz` 仍只保存四个原始 activation key。显式 `time` 数组只加入低 FPS 的任务感知 NPZ；100 FPS 的隐式时间公式记录在 JSON 元数据中。

## 8. 元数据与加载行为

低 FPS JSON 会包含类似信息：

```json
{
  "activation_info": {
    "file": "song.activ.30fps.npz",
    "fps": 30,
    "source_fps": 100,
    "num_frames": 4639,
    "duration_seconds": 154.633,
    "time_unit": "second",
    "frame_time_formula": "time[j] = j / fps",
    "activation_kind": "task_aware_postprocessed",
    "event_sigma_seconds": 0.016666666666666666,
    "methods": {
      "beat": "final_dbn_events_gaussian_rasterization",
      "downbeat": "final_dbn_events_gaussian_rasterization",
      "segment": "final_boundaries_gaussian_rasterization",
      "label": "overlap_weighted_average_then_normalize"
    }
  }
}
```

`allin1.load_result('song.json')` 的选择顺序为：

1. JSON 有 `activation_info.file` 时，加载该文件；
2. JSON 没有 activation 元数据时，回退加载旧版 `song.activ.npz`；
3. 文件不存在时保留 `activations=None`，不伪造结果。

## 9. 兼容性矩阵

| 调用 | 文件名 | 数据语义 | 是否含 `time` |
| --- | --- | --- | --- |
| 不使用 `--activ` | 无 NPZ | 不导出 activation | 否 |
| `--activ` | `.activ.npz` | 官方 100 FPS 原始 sigmoid/softmax | 否 |
| `--activ --activ-fps 30` | `.activ.30fps.npz` | 任务感知后处理 | 是 |
| 加载旧 JSON + `.activ.npz` | `.activ.npz` | 旧版 100 FPS 原始 activation | 否 |

## 10. 已完成单元与接口验证

服务器现有环境中的执行命令：

```bash
cd /opt/data/private/ChoreoGraph/Module1_music/third_party/all-in-one-albus-y
PYTHONPATH=src \
  /opt/data/private/ChoreoGraph/Module1_music/.conda/envs/allin1/bin/python \
  -m unittest discover -s tests -p 'test_activation_*.py' -v
```

结果：21 个测试全部通过。

覆盖内容包括：

- 1000 个 100 FPS 源帧转换为 300 个 30 FPS 目标帧；
- 非整秒末帧采用 `ceil` 且常量信号保持不变；
- `time[j]` 与 `j / 30` 一致；
- 非整数采样比下 beat 不丢失；
- segment 只使用内部最终边界；
- 十类 label 每帧归一化；
- 100 FPS 与 30 FPS 的 `run_inference()` 分流；
- CLI 参数传递与非法组合拒绝；
- 30 FPS 文件命名、JSON 元数据和自动加载；
- 100 FPS 文件名与 key 保持兼容；
- 旧版无元数据 JSON 的加载；
- FPS、文件名和 sigma 的缓存一致性。

## 11. 20 首真实 WAV 秒级重建验收

### 11.1 验收目标与基准

本轮验收不使用 Harmonix 自带的 beat、downbeat、段落边界或段落标签。它验证的是 activation 导出后能否重建 MIR 原版 All-In-One 的秒级结果，不是相对于人工标签的模型准确率评测。

三组数据使用相同的 20 首 WAV、`harmonix-fold0` 模型和已有 Demucs/频谱缓存：

1. **秒级基准**：MIR 官方仓库运行 `--activ` 时同时产生的原生 JSON；
2. **100 FPS 对照组**：从 MIR 官方 `.activ.npz` 重放官方 beat/downbeat DBN 与段落后处理，得到秒级 JSON；
3. **30 FPS 实验组**：当前分支运行 `--activ --activ-fps 30`，再从任务感知 activation 重建秒级 JSON。

样本取自 fold 0 中已有完整缓存的最短 20 首 WAV。Harmonix 清单只用于定位 WAV 和 fold，不读取其中的任何标注。完整样本清单、命令和逐首结果保存在：

```text
/opt/data/private/ChoreoGraph/Module1_music/outputs/
  allin1-activation-roundtrip-20wav-20260804/
```

### 11.2 秒级重建规则

- MIR 100 FPS 对照组使用官方代码相同的 PyTorch 通道组合、DBN 解码及段落后处理；
- 30 FPS 的 beat、downbeat 和 segment 在各自通道上取大于等于 0.5 的局部峰值，秒数按 `frame_index / 30` 计算；
- 30 FPS label 在重建出的相邻段落边界之间求帧均值，再取 `argmax`；
- 100 FPS 严格事件匹配容差为 1 ms；30 FPS 匹配容差为 18 ms，略大于半帧 $16.667$ ms；
- BPM 由重建 beat 秒数按官方规则重新估计。

### 11.3 事件时间误差

| 组别 | 事件 | 匹配/基准 | 漏检 | 多检 | MAE (ms) | P95 (ms) | 最大误差 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MIR 100 FPS | Beat | 7099/7100 | 1 | 1 | 0.000000 | 0.000000 | 0.000000 |
| MIR 100 FPS | Downbeat | 1783/1783 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| MIR 100 FPS | Segment boundary | 219/219 | 0 | 0 | 0.000000 | 0.000000 | 0.000000 |
| 当前分支 30 FPS | Beat | 7100/7100 | 0 | 0 | 8.286854 | 16.666667 | 16.666667 |
| 当前分支 30 FPS | Downbeat | 1783/1783 | 0 | 0 | 8.338007 | 16.666667 | 16.666667 |
| 当前分支 30 FPS | Segment boundary | 219/219 | 0 | 0 | 8.066971 | 16.666667 | 16.666667 |

MIR 100 FPS 的 beat 严格统计中只有一个例外：`0482_redsolocup` 的第 76 个 beat，原生 JSON 为 55.33 s，从保存的 100 FPS activation 重放 DBN 后为 55.32 s，正好相差一个 100 FPS 帧。若按一帧 10 ms 容差计，它同样是 7100/7100 全部匹配。其余 7099 个 beat 以及全部 downbeat、段落边界均逐值一致。这里表中的 0 ms 是 7099 个严格匹配事件的误差，不能解释为该单帧例外不存在。

30 FPS 三类事件全部匹配，最大误差均为 $16.667$ ms，恰好是 30 FPS 的半帧量化上界。平均有符号误差分别为 beat $+0.466$ ms、downbeat $+0.576$ ms、segment boundary $+0.183$ ms，没有明显的系统性提前或滞后。

### 11.4 标签与 BPM

| 组别 | 段落标签正确数 | 逐首标签序列完全一致 | BPM 完全一致 | BPM MAE | BPM 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MIR 100 FPS | 239/239 | 20/20 | 20/20 | 0.00 | 0 |
| 当前分支 30 FPS | 239/239 | 20/20 | 7/20 | 1.65 | 9 |

30 FPS label 在 239 个段落上全部恢复为原版类别，说明区间加权平均与任务语义相容。BPM 是从量化后的 beat 间隔再次估计并取整的派生值，对毫秒级时间扰动较敏感；因此 BPM 不完全一致不代表 beat 发生漏检或多检。若下游要求 BPM 与原生 JSON 完全一致，应直接保留 JSON 中的原生 BPM，不应从 30 FPS 网格重新估计。

### 11.5 运行与产物完整性

- MIR 官方原生 JSON + 100 FPS activation：84.625 秒；
- 当前分支 30 FPS activation：72.055 秒；
- 两组均命中 20/20 Demucs 缓存和 20/20 频谱缓存；
- 官方输出 20 份 JSON + 20 份 NPZ；
- 分支输出 20 份 JSON + 20 份 NPZ；
- 两组各生成 20 份秒级重建 JSON；
- key、帧数、label 形状与归一化、JSON 核心结果一致性等产物检查 120/120 通过。

上述墙钟时间只记录本次执行，不作为严格性能结论，因为运行顺序、GPU 预热和缓存状态没有做交叉控制。

### 11.6 验收结论

在这 20 首 WAV 上，当前分支的 30 FPS activation 可以无漏检、无多检地重建全部 beat、downbeat 和段落边界，时间误差受 30 FPS 半帧量化上界约束，段落类别与 MIR 原生秒级输出完全一致。因而本轮验证支持“30 FPS 任务感知 activation 可用于秒级结构重建”的设计目标。

本结论不等同于相对人工标注的准确率提升，也不能替代更大样本、长音频、不同 fold 模型、多进程和冷缓存条件下的后续验证。

## 12. 后续验收建议

- 扩展到不同长度、曲风和 fold 的样本，不只使用最短缓存样本；
- 在冷缓存条件下分离测量 Demucs、频谱、模型推理和导出层耗时；
- 测量长音频的峰值内存和任务感知导出层额外开销；
- 在数据集预处理流程中验证多进程、100/30 FPS 切换和自定义 sigma 的缓存行为；
- 若业务消费 BPM，明确选择“保留原生 JSON BPM”还是“从 30 FPS beat 重新估计”。

这些验收均不需要重新训练模型，也不需要修改 `cfg.fps`。
