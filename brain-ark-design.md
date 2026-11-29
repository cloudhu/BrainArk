# 脑舟 Brain Ark —— 基于 Bevy ECS 的人脑仿真模拟游戏设计

## 0. 定位

一个可玩的「虚拟脑实验室」。玩家不操控角色，而是施加刺激、观察脉冲、修改连接，用实验反过来推断脑的工作原理。

双目标：
- **游戏目标**：从脑干反射 → 小脑预测 → 皮层感知 → 面孔识别 → 意识整合，逐层解锁脑功能。
- **科研目标**：可记录的实验沙盒。虚拟损伤、光遗传式激活、假设—验证闭环，让仿真本身产生关于脑工作方式的洞见。

---

## 1. ECS 概念映射

| 神经科学概念 | Bevy 对应 | 说明 |
|---|---|---|
| 神经元 | `Entity` | 一个实体 = 一个神经元 |
| 膜电位 / 权重 / 递质 / 细胞类型 | `Component` | 挂在神经元实体上 |
| 脑区 / 神经网络 | `Query` 过滤器 + `Resource` | 用 `Region` 组件筛选群体 |
| 神经脉冲传播 / 可塑性 | `System` | `FixedUpdate` 中按阶段调度 |
| 全局递质浓度 / 仿真时钟 / 脉冲队列 | `Resource` | 脑内环境 |
| 外部刺激 / 脉冲事件 | `Event` 或缓冲 `Resource` | 解耦读写，避免查询冲突 |

设计原则：**突触不独立成实体**，而是作为突触前神经元的 `Synapses` 组件数据。这样严格保持「Entity = 神经元」。若规模扩展到千万级，再改为独立突触实体 + 稀疏索引。

---

## 2. 组件设计（Component）

### 2.1 神经元本体

```rust
#[derive(Component)]
pub struct Neuron;                       // 标记：本实体是神经元

#[derive(Component)]
pub struct Membrane {
    pub potential: f32,                  // 当前膜电位 (mV)
    pub resting:   f32,                  // 静息电位，默认 -70
    pub threshold: f32,                  // 发放阈值，默认 -55
    pub refractory_left: f32,            // 剩余不应期 (s)
}

#[derive(Component)]
pub enum Kind { Excitatory, Inhibitory, Modulatory }  // 谷氨酸 / GABA / 多巴胺等

#[derive(Component)]
pub enum Region {
    Brainstem,                           // 脑干：觉醒、呼吸、心跳、反射
    Cerebellum,                          // 小脑：时序、预测、运动误差修正
    Thalamus,                            // 丘脑：中继与门控
    Cortex(CorticalArea),                // 大脑皮层
    Hippocampus,                         // 海马：记忆巩固
    Amygdala,                            // 杏仁核：情绪效价
    FacePatch(FacePatchId),              // 面孔斑块（颞叶/梭状回）
}

#[derive(Component)]
pub enum Modality {
    Vision, Audition, Olfaction, Gustation, Touch,
    Proprioception, Consciousness,
}

#[derive(Component)]
pub struct Synapses {
    pub outgoing: Vec<Synapse>,
}
pub struct Synapse {
    pub target: Entity,
    pub weight: f32,                     // 可为正/负
    pub delay:  f32,                     // 轴突传导延迟 (s)
    pub transmitter: Transmitter,
}
```

### 2.2 可塑性与状态

```rust
#[derive(Component)]
pub struct Plasticity {
    pub rule: PlasticityRule,            // Hebb / STDP / 稳态缩放
    pub eligibility: f32,                // 资格迹，用于奖励调制
    pub last_spike_time: f32,
}

#[derive(Component)]
pub struct Activity {
    pub recent_spikes: ArrayVec<f32, 16>, // 最近脉冲时间，供 STDP 与可视化
    pub trace: f32,                       // 低通滤波后的激活强度 (BOLD 代理)
}

#[derive(Component)]
pub struct Spatial { pub pos: Vec3 }      // 脑内三维坐标，用于渲染与层间距离

#[derive(Component)]
pub struct Glial { pub clearance: f32 }   // 胶质细胞：递质清除率
```

### 2.3 全局资源（Resource）

```rust
#[derive(Resource)]
pub struct BrainClock { pub tick: f32, pub dt: f32 }

#[derive(Resource)]
pub struct Neurochemicals {
    pub dopamine: f32, pub serotonin: f32,
    pub gaba: f32, pub glutamate: f32,
}

#[derive(Resource, Default)]
pub struct SpikeQueue { pub pending: Vec<PendingSpike> }
pub struct PendingSpike { pub target: Entity, pub charge: f32, pub arrive_at: f32 }
```

---

## 3. 系统与调度（System）

`FixedUpdate` 固定步长（如 1 ms 生物时间），保证可复现与数值稳定。

| 顺序 | System | 职责 |
|---|---|---|
| 1 | `sense_stimuli` | 把视觉/听觉等外部刺激转成特定脑区的脉冲序列 |
| 2 | `integrate_and_fire` | 膜电位衰减；达阈值则发放，清空电位，进入不应期；写入 `SpikeQueue` |
| 3 | `deliver_spikes` | 按 `arrive_at` 投递脉冲到目标膜电位，施加递质效应 |
| 4 | `apply_plasticity` | STDP / Hebb 更新权重；多巴胺门控资格迹 |
| 5 | `region_dynamics` | 分脑区特化逻辑（见第 4 节） |
| 6 | `homeostasis` | 稳态缩放、胶质清除、能量 budgets |
| 7 | `update_traces` | 更新 `Activity::trace`，供成像系统读取 |

`Update` 阶段（渲染帧）：`imaging_system`（fMRI/BOLD 代理热图）、`render_neurons`（instanced mesh）、`ui_system`（实验面板）。

用 `.chain()` 或 `.after()` 显式声明顺序，避免查询冲突。

---

## 4. 脑区建模

### 4.1 脑干（Brainstem）
- 起搏器神经元集群产生节律（呼吸、心跳基线）。
- 上行网状激活系统：全局唤醒度 → 调制 `Neurochemicals` 与皮层神经元阈值。
- 反射弧：感觉输入 → 少量中间神经元 → 运动输出，最短通路。
- 受损表现：唤醒丧失、反射消失。

### 4.2 小脑（Cerebellum）
- 平行纤维 / 攀缘纤维类比：苔状纤维携带「意图副本」，攀缘纤维携带「误差信号」。
- 时序预测：对脉冲到达时间做超前估计，输出修正量到运动皮层。
- 运动学习：误差驱动权重长时压抑（LTD）。
- 受损表现：意向性震颤、过冲、时序失准。

### 4.3 大脑皮层（Cortex）
- 六层结构用 `CorticalLayer { L1..L6 }` 组件标记；L2/3 → L5 前馈，L5 → L2/3 反馈。
- 层级特征检测：V1 边缘/朝向 → V2/V4 形状/颜色 → IT 物体。
- 预测编码：上层发送预测，下层返回残差。

### 4.4 边缘系统
- 海马：STDP 快速形成情景记忆，睡眠期重放（离线 replay）巩固到皮层。
- 杏仁核：给感觉输入打情绪效价，经多巴胺影响可塑性速率。

### 4.5 意识（Consciousness）
- 全局工作空间模型的 ECS 实现：`Consciousness` 组件标记「广播节点」。
- 只有当某神经集群的 `Activity::trace` 超过阈值并持续足够时间，才可进入全局广播，被全脑读取。
- 可切换整合信息理论（IIT）指标作为对照实验：计算分区间的互信息 Φ 代理值。

---

## 5. 核心案例：面孔斑块（Face Patches）

神经学依据：Tsao 等人在猕猴颞下皮层发现数个蓝莓大小、选择性响应面孔的块状区域（ ML / MF / AL / AM 等）。人类同源区为梭状回面孔区（FFA）与枕叶面孔区（OFA）。该网络呈层级化：后部编码局部特征，前部编码整体身份，并获得对位置、大小、视角的恒常性。

### 5.1 ECS 实现

```rust
#[derive(Component, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FacePatchId { PL, ML, MF, AL, AM }

// 每个斑块 = 一群带 FacePatch(id) 的神经元实体
// 层级连接由 Synapses 显式给出：
//   PL → ML → MF → AL → AM
```

每个斑块内部contains：
- **特征调谐神经元**：对特定面孔维度（眼距、鼻形、轮廓）有高斯调谐曲线。
- **抑制性中间神经元**：侧向抑制，制造稀疏编码。
- **恒常性训练**：同一身份以不同位置/尺度/视角呈现，STDP 使前部斑块逐步抹去非身份变量。

### 5.2 可观察的关键现象

| 现象 | 仿真对应 | 玩家操作 |
|---|---|---|
| 面孔选择性 | 面孔刺激下 FFA 集群 trace 显著高于物体刺激 | 交替呈现面孔/物体，看热图差异 |
| 整体加工 | 打乱五官顺序后 AM 响应骤降 | 「撒切尔效应」实验关卡 |
| 恒常性 | 同一面孔换视角仍激活 AM | 逐步变换视角训练 |
| 面孔失认 | 损伤 MF/FFA → 能描述五官却无法识别身份 | 虚拟损伤 + 识别任务 |

### 5.3 虚拟损伤系统

```rust
fn lesion_region(
    mut commands: Commands,
    q: Query<Entity, With<Region>>,
    target: Res<LesionTarget>,
) {
    for e in &q {
        if region_matches(e, &target) {
            commands.entity(e).insert(Destroyed);
        }
    }
}
```

`Destroyed` 神经元停止发放且不参与突触传递。玩家对比损伤前后的识别正确率，反推该区域的因果作用——这正是脑科学中损伤研究的逻辑。

---

## 6. 科研与观察接口

- **脉冲栅格图（raster plot）**：按脑区分组显示发放时间。
- **权重热图**：可视化连接矩阵的演化。
- **BOLD 代理成像**：`Activity::trace` 低通滤波 → 类 fMRI 热图，叠加到 3D 脑模型。
- **实验记录器**：导出 spike times、weight matrix、刺激条件为 CSV，供离线分析。
- **假设—验证闭环**：玩家写下假设（如「MF 受损不影响亮度判断」），系统自动生成对照实验并检验。

---

## 7. 性能要点

- `FixedUpdate` 与渲染解耦，仿真步长可调。
- 连接稀疏化：每神经元平均出度控制在 50–200。
- 按 `Region` 分区批处理查询，减少跨区迭代。
- 渲染用 instanced mesh + 连接线 batching，而非逐实体 draw call。
- 固定随机种子 `SimSeed`，保证实验可复现。

---

## 8. 开发路线图

| 阶段 | 内容 | 验证标准 |
|---|---|---|
| P0 | 单神经元 + 膜电位 + 脉冲发放 | 阈值行为正确 |
| P1 | 小网络 + STDP + 脉冲队列 | 赫布学习可观察 |
| P2 | 脑干节律 + 小脑预测 | 出现节律与误差修正 |
| P3 | 皮层层级 + 面孔斑块 | 面孔选择性涌现 |
| P4 | 边缘系统 + 意识全局工作空间 | 广播阈值行为 |
| P5 | 成像/损伤/实验 UI + 游戏化关卡 | 可玩闭环 |

---

## 9. 代码骨架（主入口）

```rust
use bevy::prelude::*;

fn main() {
    App::new()
        .insert_resource(BrainClock { tick: 0.0, dt: 0.001 })
        .insert_resource(Neurochemicals::default())
        .init_resource::<SpikeQueue>()
        .add_plugins(DefaultPlugins)
        .add_systems(FixedUpdate, (
            sense_stimuli,
            integrate_and_fire,
            deliver_spikes,
            apply_plasticity,
            region_dynamics,
            homeostasis,
            update_traces,
        ).chain())
        .add_systems(Update, (imaging_system, render_neurons, ui_system))
        .add_systems(Startup, build_brain)
        .run();
}

fn build_brain(mut commands: Commands) {
    // 生成脑干、小脑、皮层、面孔斑块的神经元群体
    // 并按 Region 层级建立 Synapses
}
```

---

## 10. 设计哲学

仿真不是把脑「画」出来，而是把脑的**因果机制**跑起来。当玩家损伤 MF 斑块，看到识别率崩塌而亮度判断完好时，他不是在玩一个预设动画，而是在重复一次真实的科学推断。游戏的价值，正在于让这种推断变得可触摸。

---

## 11. 实现状态（2026-11-29）

已落地为可编译、可测试的 Cargo workspace（`crates/brain-ark-core` + `crates/brain-ark-cli`），基于 `bevy_ecs`/`bevy_app` 0.20.1：

- 组件与资源按第 2、3 节实现；`BrainPlugin` 注册 `BrainSchedule` 八阶段链。
- 调度顺序经实验修正为：时钟 → 刺激 → 脑干起搏 → 脉冲投递 → 积分发放 → 可塑性 → 稳态 → BOLD 迹。投递必须先于积分，否则 EPSP 会被泄漏吞掉。
- BOLD 迹为带 `dt/tau` 因子的一阶指数滤波；漏乘 `dt` 会导致数值发散为 NaN。
- 面孔层级仅 PL 接受直接感觉驱动，MF/AL/AM 依赖前级前馈——否则损伤 MF 不会切断 AM 响应。
- 7 项集成测试覆盖：阈值发放、不应期、STDP、面孔选择性、层级潜伏期、MF 损伤效应、脑干节律。
- CLI 支持 `--ticks/--stimulus/--lesion/--seed/--out`，输出脉冲栅格 CSV。

未实现：完整意识/IIT 指标与撒切尔效应关卡。这些属于 P4/P5，可在headless 核心之上继续叠加。

---

## 12. 可视化界面（2026-11-29 追加）

新增 `crates/brain-ark-viz`，面向项目经理的桌面演示界面：

- 技术栈：`bevy` 0.20.1 默认渲染栈 + `bevy_egui` 0.43.1 + `rfd` 0.18 文件选择 + `image` 0.25 解码；中文用系统 `simhei.ttf` 注入 egui 字体表。
- 交互：分别上传两张人脸照片 → 图像预览 → 「运行比对」→ 显示 PL/ML/MF/AL/AM 五个斑块的激活条、发放脉冲数、融合相似度与「同一人/不同人」判定。
- 判定链路：图像居中裁剪 → 64×64 灰度 → 34 维特征（4×4 亮度网格 + Sobel 方向直方图 + 投影 + 对称性 + 对比度）→ 7 个视觉通道强度重标定 → 驱动 Brain Ark 仿真 120 tick → AM 激活 + 层级迹构成 17 维身份嵌入 → 余弦相似度；最终分数 = 0.6×仿真相似度 + 0.4×图像相似度，阈值 0.82。
- 测试：`tests/face.rs` 4 项，覆盖确定性、归一化、同一图像判定为同一人、反相图像相似度下降。
- 运行：`cargo run -p brain-ark-viz`
- 局限：这是**演示级**仿真判定，不是经标注数据训练的生产级人脸识别；没有实际人脸检测/对齐，输入应为已裁剪的人脸图。GUI 实机交互在本环境无法验证，仅确认可编译链接。

---

## 13. 机制修订（2026-11-29 审计后）

审计发现三项 P0 缺陷使「同人判定」恒返回「同一人」，已按依赖顺序修复。

### 13.1 可塑性改为事件驱动 + 乘性软边界

原实现用 `pre.last_spike()` 与 `post.last_spike()` 配对，这两个值在长时间内不变，导致**同一对脉冲每 tick 被重复结算**；200 tick 后 PL→ML 全部 15 条突触权重顶到 `weight_max`。现改为：

- `Synapse` 记录 `settled_pre` / `settled_post`，同一脉冲对只学习一次；
- LTP 由突触后脉冲触发，LTD 由突触前脉冲触发，两者使用不同事件，同一时刻共同发放不会重复计账；
- 权重按 `1 - w/w_max` 的乘性因子收敛，不再出现硬饱和。

实测 300 tick 后 PL 出站权重 `min≈0.02 / p50≈0.43 / max≈0.82`，分布分散，无一条触及边界。

### 13.2 强度改为感受器电流，实现率编码

原实现每次刺激只投递一个大电荷（`intensity × 20 mV`），阈值间隙 15 mV，于是强度退化为「是否 ≥ 0.75」的二值判决：0.6 以下完全不发放，0.75 与 1.0 的发放数完全相同（均 240）。

现改为：

- 新增 `Drive` 组件，刺激以**每 tick 电流**（`intensity × drive_gain`）形式注入感觉神经元，持续 `drive_duration`；
- 膜时间常数改为生理值 `tau_membrane = 20 ms`（此前 `leak = 0.5/tick` 相当于 2 ms）；
- 积分顺序改为「先注入电流、再泄漏、再判阈值」，不应期内钳制到静息电位。

V1 发放数随强度单调变化：0.3 → 30、0.6 → 69、1.0 → 99（300 tick）。

### 13.3 面孔层级按特征调谐配对

原实现斑块之间全连接，各特征通路的响应被平均成一个标量，逐神经元嵌入随之退化。现改为 `connect_tuned`：只有偏好同一特征的神经元之间才建立突触，四条特征通路独立传递。层级权重提高到 1.8，使 4 个斑块的发射率足以逐级传播。

### 13.4 相似度改为距离度量 + 标定阈值

原用余弦相似度，34 维特征全为非负，共享正直流分量，任意两图相似度都接近 1（4 类迥异图像实测 0.867–0.988，全部高于阈值 0.82）。

现改为：

- 图像特征扩为 90 维（8×8 亮度块 + 方向直方图 + 行列投影 + 镜像差 + 对比度），保留空间布局；
- 仿真嵌入为 5 斑块 × 4 神经元 × （发放数 + 首次发放潜伏期）= 60 维；
- 相似度 = `1 / (1 + L1距离 / 尺度)`，尺度分别取 12（嵌入）与 0.012（图像）；
- 融合分数 = 0.4 × 仿真 + 0.6 × 图像（图像项可分性更高，标定时同/异距离比为 8 倍对 3 倍）；
- 阈值 0.82 由 `examples/calibrate.rs` 在 6 身份 × 3 样本上标定，实测 TPR = 1.000、FPR = 0.067。

### 13.5 比对协议：同初始条件的两个受控实例

曾尝试在一个大脑里先后呈现 A、B，实测同人样本的嵌入距离反而大于异人（L1 3.77 对 3.51）：第一次呈现改变了权重与静息电位，第二次无法与第一次同条件比较。故采用两个同种子、同结构、同初始权重的受控实例，唯一变量是输入图像，并加入 `reset_fast_state` 清除偶发状态。

### 13.6 验证

- `cargo fmt --check` PASS
- `cargo clippy --workspace --all-targets` 0 warning
- `cargo test --workspace` 15/15 PASS（core 9 + viz 6），其中 4 项为修复后新增的否定用例
- 复核审计实验：4 类迥异图像全部判为「不同人」（融合分 0.39–0.73），同一图像 1.000 判「同一人」

---

## 14. 抑制性中间神经元（2026-11-29）

审计把「全网没有抑制性中间神经元」列为 P1：`Kind::Inhibitory` 已定义却从未构造，
网络只有全开与全关两个稳态。本章记录补全该缺口时的设计与实测。

### 14.1 两类细胞，各自解决一个不同的问题

| 亚型 | 解剖靶位 | 替代运算 | 在本模型中的作用 |
|---|---|---|---|
| PV 篮状细胞 | 锥体细胞胞体周围 | 分裂式归一化 | 由总体活动驱动、抑制整个群体，压缩动态范围 |
| SST 细胞 | 锥体细胞远端树突 | 侧抑制 | 由本通道驱动、抑制其他通道，拉开通道间对比 |

两者不可互换。PV 若按通道一一对应，只会压抑自己的输入源，得到的是等比增益
衰减；SST 若不区分通道，则只是重复了 PV 的归一化。

### 14.2 抑制必须用电导实现

若把抑制当作负电流相加，强抑制会把膜电位推到 −100 mV 以下，神经元需要几十个
tick 才能爬回阈值，网络只是从两态变成三态（开 / 关 / 死），并没有获得归一化。

现实现为电导型：

```text
V ← V + (E_Cl − V) · g ,   g = min(0.85, |charge| · 0.08)
```

抑制电流随膜电位自动减弱（`E_Cl − V` 逼近 0），电位不会穿过反转电位。抑制只
压缩响应幅度、不改变工作点——这正是分裂式归一化能成立的前提。

### 14.3 三类细胞的参数必须分开

| 参数 | 锥体细胞 | PV | SST |
|---|---|---|---|
| 膜时间常数 | 20 ms | 8 ms | 15 ms |
| 阈值 | −55 mV | −52 mV | −54 mV |
| 不应期 | 5 ms | 2 ms | 4 ms |

PV 的 8 ms 时间常数使它跟踪输入包络而非峰值，抑制强度才能随总活动连续变化；
2 ms 不应期允许它跟上强输入；−52 mV 的高阈值则要求多路兴奋汇聚才启动抑制，
避免单个突触事件就把信号在源头抹平。

### 14.4 抑制性突触不做谷氨酸能 STDP

iSTDP（依赖突触后放电率的反赫布规则）与谷氨酸能 STDP 是两套机制。本模型未实现
iSTDP，故中间神经元置为 `PlasticityRule::Static`。用错误的规则改写抑制强度，
比不动它更糟。

### 14.5 消融对照（因果证据）

`BrainConfig::interneurons` 提供消融开关。同一批样本、同一阈值扫描，只切换抑制：

| 指标 | 关闭抑制 | 开启抑制 |
|---|---|---|
| 嵌入 L1「异/同」距离比 | 15.15 | **23.05**（+52%） |
| 同人相似度均值 | 0.9236 | 0.8389 |
| 异人相似度均值 | 0.6896 | 0.4848 |
| 类间间距 | 0.2340 | **0.3541** |
| 最优阈值处 TPR / FPR | 1.000 / 0.067 | **1.000 / 0.052** |

判定质量提升有限（FPR 0.067 → 0.052），原因是图像特征项本身已近乎完全可分，
融合分由它主导。真正的收益在仿真表征本身：嵌入的可分性提高了一半。

### 14.6 响应抑制判据

检验归一化的判据不是「加抑制后总量变少」，而是**固定目标通道输入、只抬高干扰
通道，目标通道的反应必须被压低**。MF 的 EyePair 通道固定 0.6 实测：

| 其他通道强度 | 关闭抑制 | 开启抑制 |
|---|---|---|
| 0.2 | 7 | 7 |
| 0.5 | 13 | 7 |
| 0.9 | 9 | 3 |

关闭抑制时目标通道反应不降反升（稳态机制把静息电位整体上移所致），开启后单调
被压低——分母在起作用。

### 14.7 顺带修正的度量失配

嵌入距离整体放大约一倍后，`EMBEDDING_SCALE = 12` 已失配：它把同人与异人分别
映射到 0.949 与 0.902，相差 0.047，仿真项在判定中几乎无效。按「同人平均距离
的 2 倍」改为 2.5，同人落在 0.67 附近、异人落在 0.38 附近。

这暴露了一个此前被忽略的耦合：相似度尺度与网络动力学绑定，动力学一变就必须
重标定，否则该项会静默失效。

### 14.8 新增测试（5 项）

1. `inhibitory_input_clamps_at_gaba_reversal` — 40 次强抑制后电位必须低于静息、
   且不得穿过 −78 mV。负电流实现会到 −100 以下，此断言直接排除该错误。
2. `interneurons_fire_and_suppress_excitatory_response` — 开关关闭时中间神经元
   发放为 0、开启时 > 0，且兴奋性总发放下降。
3. `distractor_load_suppresses_target_channel` — 响应抑制在开启抑制时显著强于关闭。
4. `ablation_keeps_network_alive` — 抑制不得把网络压死。
5. `stdp_weights_do_not_saturate` 等旧测试在抑制生效后仍须通过。

验证：`cargo fmt --check` PASS，`cargo clippy --workspace --all-targets` 0 warning，
`cargo test --workspace` **19/19 PASS**（core 13 + viz 6）。
