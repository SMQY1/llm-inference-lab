# ProSan 推理阶段 Profiling 实验报告
基于 PyTorch Profiler 的算子级性能分析

数据来源：AutoDL RTX 4090 D 推理轨迹 prosan_trace.json整理日期：2026 年 12


## 摘要
本报告对在 AutoDL 平台 RTX 4090 D 显卡上运行 prosan_gpu.py 推理脚本所采集的 PyTorch Profiler 轨迹数据（prosan_trace.json）进行了系统分析。该轨迹文件约 151 MB、525 万行，记录了完整的算子级时间线与 CUDA 事件。分析表明：本次为开启 with_stack=True 与 profile_memory=True 的深度采集，插桩开销导致总墙钟时间严重膨胀至约 1318.46 秒（约 22 分钟），此数值仅用于统计内部算子相对分布，不代表真实端到端延迟；GPU kernel 实际计算耗时仅 52.70 秒，占比约 4.0%，呈现出显著的 CPU / kernel 启动（launch）瓶颈特征。耗时最高的 GPU kernel 为 cublasGemv（批次为 1 的矩阵向量乘，累计 19.42 秒）与 FMHA 注意力 kernel（4.19 秒）；CPU 侧则以 aten::scaled_dot_product_attention（283.26 秒）与 aten::matmul（271.32 秒）为主。报告最后给出面向推理加速的若干方向，作为后续研究工作的参考。


## 一、实验背景与目的
本研究围绕 ProSan 方向的最小复现展开，当前处于推理阶段 profiling 环节。Profiling（性能剖析）的目的是在算子粒度上刻画模型推理过程中的时间分布与资源利用情况，识别性能瓶颈，为后续优化与实验设计提供量化依据。

本次实验在 AutoDL 平台租用的 GPU 实例上完成，使用 PyTorch Profiler 采集推理过程中的 CPU 算子、CUDA kernel、运行时 API、内存拷贝等事件，导出为 Chrome Trace（Kineto）格式的 JSON 文件，下载至本地后进行分析。


## 二、实验环境与数据

### （一）硬件与软件环境

| **项目** | **配置** |
| --- | --- |
| 计算平台 | AutoDL 云 GPU 实例 |
| GPU 型号 | NVIDIA GeForce RTX 4090 D |
| 显存容量 | 23.52 GiB（25,252,724,736 字节） |
| 计算能力 | 8.9（SM 架构 89） |
| SM 数量 | 114 |
| 每 Block 最大线程数 | 1024 |
| CUDA 驱动版本 | 13020 |
| CUDA 运行时版本 | 13000 |
| cuPTI 版本 | 130001 |
| 主机标识 | autodl-container-f6ad4eaf8a-70e4f591 |


### （二）采集配置
轨迹元信息显示，本次 Profiling 开启了调用栈记录（with_stack=1）、内存剖析（profile_memory=1）与张量形状记录（record_shapes=1），时间显示单位为毫秒（ms）。


### （三）数据文件

| **项目** | **数值** |
| --- | --- |
| 文件名 | prosan_trace.json |
| 文件大小 | 约 151 MB |
| 行数 | 5,250,339 行 |
| 完整事件数 | 410,771 个 |
| 事件类型分布 | X 312,553；i 51,247；f / s 各约 2.4 万；M 60 |
| 类别分布 | python_function 174,893；cpu_op 90,739；cuda_runtime 23,698；kernel 22,974；gpu_memcpy 227 |


### （四）被调用脚本
从 Python 函数事件可见，主流程为 prosan_gpu.py(main) → torch decorate_context → transformers/generation/utils.py 的 generate 接口 → _sample 采样路径。可判断本次推理调用 HuggingFace Transformers 的 generate 接口并采用采样解码；_sample 阶段耗时 1265.71 秒，是整条调用链的主体。


## 三、总体时间分析

### （一）时间跨度
全部完整事件（ph=X）的时间跨度为 1318.46 秒，起止时间戳约为 6,655,357,511,569 ms 与 6,655,358,830,026 ms（轨迹内部时间基准）。


### （二）三类时间的量级对比

| **维度** | **数量** | **累计耗时** | **说明** |
| --- | --- | --- | --- |
| 墙钟时间 | — | 1318.46 s | 本次为开启 with_stack=True 与 profile_memory=True 的深度采集，插桩开销导致总耗时严重膨胀；此数值仅用于统计内部算子相对分布，不代表真实端到端延迟。 |
| GPU kernel 计算 | 22,974 个 | 52.70 s | 真正在 GPU 上执行的算子 |
| CPU op | 90,739 个 | 2008.71 s | CPU 侧算子记录（含相互等待，非互斥） |
| CUDA runtime API | 23,698 个 | 177.80 s | 含 cudaLaunchKernel 168.01 s |

需要说明的是，CPU op 的累计耗时大于墙钟时间，是因为其中大量时间为 CPU 等待 GPU 完成异步任务的时间，与 GPU kernel 时间存在重叠，二者不可直接相加。同样，cudaLaunchKernel 的耗时也与 CPU 执行时间重叠。


### （三）核心判断

| 本次 profiling 揭示的是相对分布特征：GPU 计算时间仅占极小比例（约 4.0%），大部分时间消耗在细碎的 kernel 启动与 CPU 调度上。这是典型的启动受限（launch-bound）/ CPU 受限推理特征。需注意，插桩开销使总耗时严重膨胀；在剥离 profiler 插桩后，绝对耗时虽会大幅下降，但“细碎 kernel 启动开销占比过高”这一结构性瓶颈依然存在（主导为 batch=1 的 Gemv 与 Flash Attention）。 |
| --- |


## 四、GPU Kernel 分析

### （一）耗时分布

| **指标** | **数值（微秒）** |
| --- | --- |
| 最小值 | 0.864 |
| 中位数 | 1.184 |
| 平均值 | 2.294 |
| 90 分位 | 4.512 |
| 99 分位 | 11.265 |
| 最大值 | 106.305 |

中位数仅约 1.18 微秒，说明绝大多数 kernel 极其短暂，符合小批次、逐 token 生成场景下大量小张量运算的特征。


### （二）Top 10 热点 Kernel

| **排名** | **Kernel（简化）** | **累计耗时** | **调用次数** |
| --- | --- | --- | --- |
| 1 | cublasGemv（strided batched，模板 9） | 19.423 s | 3348 |
| 2 | fmha_cutlass（Flash Attention，f32，64x64，sm80） | 4.192 s | 372 |
| 3 | cublasGemv（strided batched，模板 5） | 3.802 s | 391 |
| 4 | reduce_kernel（Mean 规约，float） | 2.475 s | 1172 |
| 5 | vectorized_elementwise_kernel（Mul） | 2.223 s | 1915 |
| 6 | vectorized_elementwise_kernel（Mul 一元） | 2.084 s | 1952 |
| 7 | vectorized_elementwise_kernel（Add） | 1.783 s | 1536 |
| 8 | elementwise_kernel（Mul） | 1.725 s | 1197 |
| 9 | vectorized_elementwise_kernel（CUDAFunctor） | 1.618 s | 1556 |
| 10 | reduce_kernel（rsqrt / 规约类） | 1.283 s | 1172 |

观察可知：

矩阵向量乘（Gemv）是最大热点：两项 cublasGemv 合计约 23.23 秒，占 GPU kernel 总时间的约 44%。Gemv 而非 Gemm 占主导，是批次大小为 1 的逐 token 自回归生成的典型标志。

注意力计算次之：fmha_cutlass（Flash Memory-Efficient Attention）累计 4.19 秒，采用 f32 精度与 sm80 架构内核。

大量逐元素与规约算子：Mul、Add、Mean、rsqrt 等 kernel 数量众多，是逐层归一化、激活与残差连接的开销。


### （三）时间分布均匀性
将整个时间轴等分为 20 段，各段 GPU kernel 耗时约为 2.4–2.8 秒，高度均匀，说明推理过程是一个稳定、持续的逐 token 生成循环，不存在明显的阶段性突变。


## 五、CPU 侧与运行时分析

### （一）Top CPU 算子

| **排名** | **CPU 算子** | **累计耗时** | **调用次数** |
| --- | --- | --- | --- |
| 1 | aten::scaled_dot_product_attention | 283.261 s | 756 |
| 2 | aten::matmul | 271.323 s | 4255 |
| 3 | aten::linear | 214.091 s | 3487 |
| 4 | aten::_scaled_dot_product_attention_math | 193.733 s | 384 |
| 5 | aten::mul | 120.146 s | 5896 |
| 6 | aten::mm | 119.266 s | 3487 |
| 7 | aten::bmm | 69.174 s | 768 |
| 8 | aten::add | 67.686 s | 3207 |
| 9 | aten::_safe_softmax | 47.502 s | 384 |
| 10 | aten::pow | 44.311 s | 1556 |

CPU 侧热点与 GPU 侧一致地指向注意力与矩阵乘运算，其中 scaled_dot_product_attention 及其 math / efficient 后端占据显著比例。


### （二）CUDA 运行时 API

| **API** | **累计耗时** | **调用次数** |
| --- | --- | --- |
| cudaLaunchKernel | 168.012 s | 22854 |
| cudaOccupancyMaxActiveBlocksPerMultiprocessorWithFlags | 5.300 s | 30 |
| cudaMemcpyAsync | 2.803 s | 227 |
| cudaLaunchKernelExC | 0.663 s | 108 |
| cudaStreamIsCapturing | 0.437 s | 408 |
| cudaStreamSynchronize | 0.311 s | 68 |
| cudaMalloc | 0.262 s | 1 |

cudaLaunchKernel 被调用约 2.29 万次、累计 168 秒，与 GPU kernel 数量（22,974）基本一一对应，进一步印证 kernel 启动开销是重要瓶颈。


### （三）内存拷贝
GPU memcpy 共 227 次，累计仅 0.219 秒，其中 DtoD（Device → Device）159 次、DtoH（Device → Pinned）65 次、HtoD（Pageable → Device）3 次。单次拷贝数据量普遍很小（多为 1–8 字节），内存拷贝不是本次运行的瓶颈。整个流程仅 1 次 cudaMalloc，说明模型与缓冲区在初始化阶段一次性分配，之后稳定复用。


## 六、关键发现汇总
GPU 利用率低：从相对分布看，GPU kernel 计算仅 52.70 秒（约 4.0%），推理受 CPU 调度与 kernel 启动限制；需强调这是深度采集下的相对分布特征，剥离插桩后绝对耗时虽大幅下降，但结构性瓶颈依然存在。

逐 token 生成特征明确：主导 kernel 为 batch=1 的 Gemv，调用链为 generate → _sample，时间轴分布均匀。

kernel 极其细碎：22,974 个 kernel，中位数仅 1.18 微秒，cudaLaunchKernel 累计 168 秒。

热点集中：矩阵向量乘（约 44% GPU 时间）与 Flash Attention 是主要计算开销；CPU 侧注意力与 matmul 对应。

访存与内存拷贝非瓶颈：memcpy 累计仅 0.219 秒，且仅 1 次显存分配。


## 七、面向优化的讨论
基于上述数据，可考虑以下方向（作为后续研究参考，本次实验尚未验证）：

增大批次或采用连续批处理：将 batch=1 的 Gemv 转化为更大批次的 Gemm，提高 GPU 计算密度，是缓解 launch-bound 的直接手段。

使用 torch.compile / CUDA Graph：针对 2.29 万次细碎 kernel 调用的结构性问题，用 CUDA Graph 捕获解码步、配合算子融合来减少 launch 次数与 CPU 调度开销。

降低精度：当前 FMHA 使用 f32，可评估 FP16 / BF16 对精度与吞吐的影响。

KV Cache 复用：确认采样阶段是否充分复用键值缓存，减少重复的注意力计算。

推理框架对比：本项目已有 vLLM 相关实践，可将相同负载迁移至 vLLM，对比吞吐与延迟表现。


## 八、结论
本次 Profiling 完整刻画了 ProSan 最小复现阶段推理过程的性能画像。数据显示，当前推理的主要瓶颈并不在 GPU 算力，而在于大量细碎 kernel 带来的启动与调度开销，GPU 计算时间占比仅约 4%。需强调：本次为深度采集，插桩开销使总耗时严重膨胀，上述占比仅反映内部算子的相对分布；剥离插桩后绝对耗时虽大幅下降，但“细碎 kernel 启动开销占比过高”这一结构性瓶颈依然存在。后续优化应聚焦于提升批次并行度、减少 kernel 启动次数（算子融合 / CUDA Graph）以及精度优化等方向。本报告的分析结论与量化数据，可作为后续实验设计与论文写作的基线依据。


## 附录：数据来源说明
本报告全部数值均来自对 D:\down\prosan_trace.json 的脚本化统计，该文件为 PyTorch Profiler 导出的 Chrome Trace（Kineto）格式，采集自 AutoDL 平台 RTX 4090 D 实例。统计口径包括：按事件类别（cat）分组求和 dur 字段、按事件名聚合调用次数与总耗时、对 kernel 时长做分位数统计、按时间轴等分统计活动分布。所有数值均可回溯至源文件的对应事件字段。
