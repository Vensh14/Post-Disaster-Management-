# Lightweight CNN Architectures for Mobile Deployment

## 1. Why Lightweight CNNs Exist

Standard CNNs (VGG, ResNet-50/101, Inception) were designed for accuracy on
server-class GPUs, not for phones, drones, or embedded boards. Lightweight
CNN research exists to answer one question: **how much accuracy can be kept
while drastically cutting parameters, FLOPs, latency, and memory**, so a
model can run in real time on a mobile CPU/NPU with a small battery and
limited RAM.

The common design tools used across this family of models are:

- **Depthwise separable convolution** — splits a standard convolution into
  a depthwise (per-channel) convolution and a pointwise (1×1) convolution,
  cutting computation by roughly 8–9× for a 3×3 kernel.
- **Group convolution** — splits channels into groups that are convolved
  independently, reducing computation at the cost of cross-group
  information flow (which architectures then have to restore some other way).
- **Channel shuffle** — a parameter-free operation that mixes channels
  across groups after a group convolution, restoring information flow that
  group convolution removes.
- **Squeeze-and-Excitation (SE) blocks** — a small attention mechanism that
  re-weights channels based on global context, adding accuracy for very
  little extra compute.
- **Neural Architecture Search (NAS)** — instead of hand-designing the
  network, a search algorithm finds a good accuracy/latency trade-off
  automatically, often combined with platform-aware latency measurements.
- **Width/resolution multipliers** — simple scalar knobs that shrink the
  number of channels or the input resolution to trade accuracy for speed.

## 2. Overview of Major Lightweight CNN Families

| Architecture | Year | Key Idea | Typical Size (params) | Notes |
|---|---|---|---|---|
| **SqueezeNet** | 2016 | "Fire modules" (1×1 squeeze + 1×1/3×3 expand) | ~1.2M | One of the first "AlexNet-level accuracy, 50× fewer params" efforts; not very latency-optimized on mobile hardware. |
| **MobileNetV1** | 2017 | Depthwise separable convolutions throughout | ~4.2M | Introduced the width/resolution multiplier idea; simple, fast, but limited accuracy ceiling. |
| **ShuffleNetV1** | 2017 | Group convolution + channel shuffle | ~1.4–2.3M | Very cheap FLOPs, but group conv + shuffle overhead doesn't always translate into real speed gains on all hardware. |
| **MobileNetV2** | 2018 | Inverted residuals + linear bottlenecks | ~3.4M | Expands channels before depthwise conv, then projects back down; became the base block for most later designs. |
| **ShuffleNetV2** | 2018 | Practical, hardware-aware redesign of V1, guided by 4 empirical speed rules (equal channel width, avoid excessive group conv, avoid fragmentation, avoid element-wise ops) | ~2.3M | Explicitly optimized for **actual measured latency**, not just FLOPs — FLOPs and real speed don't always correlate. |
| **MobileNetV3** | 2019 | NAS-searched architecture + inverted residuals + SE blocks + h-swish activation | ~2.5M (Small) / ~5.4M (Large) | Combines automated search with hand-tuned refinements; comes in "Small" (low-resource) and "Large" (higher-accuracy) variants. |
| **MnasNet** | 2018 | Platform-aware NAS optimizing for real device latency directly | ~4.4M | Predecessor to MobileNetV3's search methodology. |
| **EfficientNet-Lite / EfficientNetV2** | 2019–2021 | Compound scaling of depth/width/resolution together | Varies (2.9M+) | Strong accuracy/efficiency curve, but compound scaling and Swish activation can be harder to quantize for some mobile runtimes. |
| **GhostNet** | 2020 | "Ghost modules" generate extra feature maps cheaply from existing ones via cheap linear operations | ~5.2M | Reduces redundant computation in feature maps rather than the convolution itself. |

## 3. MobileNetV3 in Detail

**What it is:** The third generation of Google's MobileNet family, produced
by combining NAS-based architecture search (MnasNet-style) with manual
refinement (the "NetAdapt" algorithm for layer-by-layer tuning).

**How it's used here:** `torchvision.models.mobilenet_v3_small`, backbone
frozen (ImageNet-pretrained), only the final classifier layer(s) retrained
for each contextual target (Landslide, Coverage, Distance, etc.) — a
standard transfer-learning approach for small datasets.

**Key building blocks:**
- Inverted residual blocks (inherited from MobileNetV2): expand → depthwise
  conv → SE block → project.
- **Squeeze-and-Excitation** attention on many blocks, improving accuracy
  with minimal extra parameters.
- **h-swish activation** (a hardware-friendly approximation of the swish
  function) in later layers, cheaper to compute on integer/mobile hardware
  than sigmoid-based swish.
- Two size variants — **Small** (~2.5M params, ~66 MFLOPs) for
  latency-critical use, **Large** for higher accuracy — letting a project
  pick a point on the accuracy/latency curve without changing architecture
  family.

## 4. ShuffleNetV2 in Detail

**What it is:** Megvii's redesign of ShuffleNetV1, notable for being one of
the first lightweight CNN papers to argue that **FLOPs are a poor proxy for
actual mobile latency**, and to derive design rules from directly measured
runtime on target hardware.

**How it's used here:** `torchvision.models.shufflenet_v2_x1_0`, entire
backbone frozen, only the final fully-connected (`fc`) layer retrained per
target — same transfer-learning pattern as the MobileNetV3 run, so the two
can be compared fairly.

**Key building blocks:**
- **Channel split + channel shuffle**: at each block, channels are split in
  two; one half passes through unchanged (identity), the other is
  processed and then the two halves are shuffled back together. This keeps
  computation low while preserving information flow across channel groups.
- Designed around four practical guidelines derived from hardware
  profiling (e.g. avoid excessive group convolution, avoid network
  fragmentation, avoid too many element-wise operations) rather than
  purely minimizing FLOPs.
- Comes in width multiples (x0.5, x1.0, x1.5, x2.0) analogous to
  MobileNet's width multiplier, giving the same kind of accuracy/speed
  dial.

## 5. Why MobileNetV3 and ShuffleNetV2 Were Selected

| Reason | Explanation |
|---|---|
| **Representing two different design philosophies** | MobileNetV3 is NAS-searched and attention-augmented (SE blocks); ShuffleNetV2 is hand-derived from direct hardware profiling and uses channel shuffle instead of attention. Comparing them shows whether an automatically searched, attention-based design or a manually hardware-guided design performs better on this specific contextual dataset. |
| **Both are genuinely mobile-first** | Neither model was designed for GPU throughput and then shrunk — both were designed from the ground up for constrained CPUs/NPUs, matching the eventual deployment target (a phone-based inspection/reporting tool). |
| **Comparable parameter/compute budgets** | MobileNetV3-Small (~2.5M params) and ShuffleNetV2-x1.0 (~2.3M params) sit in a similar size class, so the comparison isolates architectural design choices rather than one model simply being much bigger than the other. |
| **Pretrained weights readily available** | Both ship with ImageNet-pretrained weights in `torchvision`, enabling transfer learning on a small (550-image) labelled dataset without training from scratch — essential given the limited label budget in this project. |
| **Established, well-documented, widely deployed** | Both architectures are used in production mobile vision pipelines (MobileNetV3 in Android's ML Kit-style pipelines; ShuffleNetV2 in several on-device vision SDKs), so results here are relevant to real deployment, not just academic benchmarks. |
| **Different bottleneck strategies** | MobileNetV3 relies on depthwise separable convolution + channel attention; ShuffleNetV2 relies on group convolution + channel shuffle. Testing both reveals which bottleneck strategy suits the specific texture/context patterns in this dataset (e.g. landslide debris, structural damage) better. |

## 6. Suggested Report Section Titles

- *2.x Lightweight Convolutional Neural Networks for Mobile and Edge Inference*
- *2.x.1 Design Principles Behind Lightweight CNNs*
- *2.x.2 Comparative Overview of Lightweight CNN Architectures*
- *2.x.3 MobileNetV3: Architecture and Design Rationale*
- *2.x.4 ShuffleNetV2: Architecture and Design Rationale*
- *2.x.5 Justification for Selecting MobileNetV3 and ShuffleNetV2*
- *2.x.6 Summary and Motivation for Comparative Evaluation*
