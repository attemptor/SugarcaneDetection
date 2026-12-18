# 核心模块与数据来源 / Core Modules and Data Sources

## 0. 项目结构 / Project Structure

### 0.1 中文

```text
SugarcaneDetection/
├── README.md
├── CoreCode/
│   ├── HGFStem.py
│   ├── C3AMG.py
│   ├── Conv.py
│   ├── SPPF.py
│   ├── C2PSA.py
│   ├── Anchor-free Detection.py
│   └── Model_Detection.py
├── Android/                        # 安卓端部署检测模型的核心代码
├── Datasets/
│   ├── images/                     # 图像
│   └── labels/                     # 标注文件
├── improve/                        # 基线模型和改进模型以及模型逐类评测结果
│   └── test subset/
│       ├── images/                 # 测试子集图像
│       └── labels/                 # 测试子集标注
├── tools/                          # 模型转换工具
│   └── onnx2ncnn.exe               # ONNX 转 NCNN 的转换工具
└── weights/
    └──comparison/                 # 对比实验模型的权重文件
```

各文件与文件夹的作用：

| 路径 | 作用 |
| --- | --- |
| `./README.md` | 仓库说明文档，包含项目结构、模块原理与数据来源，中英双语。 |
| `./CoreCode/` | 核心模块的独立实现目录。所有文件均为即插即用模块。 |
| `./CoreCode/HGFStem.py` | HGF-Stem 下采样模块，采用双分支、两阶段递进式结构。 |
| `./CoreCode/C3AMG.py` | AMG 单元及其与 C3 集成的 C3AMG（`_RepDWLite` 重参数化深度卷积、`_BranchSEGate` 分支级门控、`AMG`、`_C3kAMG`、`C3AMG`）。 |
| `./CoreCode/Conv.py` | 卷积基础模块集合，包含 `autopad`、`Conv`、`Conv2`、`LightConv`、`DWConv`、`DSConv`、`DWConvTranspose2d`、`ConvTranspose`、`Focus`、`GhostConv`、`RepConv`。 |
| `./CoreCode/SPPF.py` | SPPF（Spatial Pyramid Pooling - Fast）空间金字塔快速池化模块。 |
| `./CoreCode/C2PSA.py` | C2PSA 注意力模块，包含 `Attention`、`PSABlock`、`C2PSA` 三个组件。 |
| `./CoreCode/Anchor-free Detection.py` | 无锚框检测头 `AnchorFreeDetect`。 |
| `./CoreCode/Model_Detection.py` |  模型性能评测脚本，完成推理与后处理，计算 P、R、mAP50、mAP75、mAP50-95，并可将结果导出为 CSV。 |
| `./Android/` | 安卓端部署检测模型的核心代码。 |
| `./Datasets/` | 数据集目录，由公开数据集整理而来，仅供学术研究使用。 |
| `./Datasets/images/` | 图像文件。 |
| `./Datasets/labels/` | 标注文件，与 `images` 中的图像一一对应。 |
| `./improve/` | 改进实验目录，存放基线模型与改进模型（HAM）的权重及评测结果。 |
| `./improve/test subset/` | 可公开的测试子集，下文表格中的全部指标均在此子集上测得。 |
| `./improve/test subset/images/` | 测试子集图像，共 367 张，均取自训练前提前划分的独立图像。 |
| `./improve/test subset/labels/` | 测试子集标注，共 367 个 YOLO 格式 txt，与图像一一对应。 |
| `./tools/` | 模型转换工具目录。 |
| `./tools/onnx2ncnn.exe` | 将 ONNX 模型转换为 NCNN 模型的转换工具，用于端侧部署。 |
| `./weights/` | 权重文件目录。 |
| `./weights/comparison/` | 对比实验所用的模型权重文件，覆盖YOLO的n/s/m/l规模。 |

### 0.2 English

```text
SugarcaneDetection/
├── README.md
├── CoreCode/
│   ├── HGFStem.py
│   ├── C3AMG.py
│   ├── Conv.py
│   ├── SPPF.py
│   ├── C2PSA.py
│   ├── Anchor-free Detection.py
│   └── Model_Detection.py
├── Android/                        # core code of the on-device Android deployment
├── Datasets/
│   ├── images/                     # images
│   └── labels/                     # annotation files
├── improve/                        # baseline model, improved model and per-class evaluation results
│   └── test subset/
│       ├── images/                 # test-subset images
│       └── labels/                 # test-subset annotations
├── tools/                          # model conversion tools
│   └── onnx2ncnn.exe               # ONNX to NCNN converter
└── weights/
    └──comparison/                  # weight files of the models used in the comparison experiments
```

Role of each file and folder:

| Path | Role |
| --- | --- |
| `./README.md` | Repository documentation covering the project structure, module principles and data sources, in Chinese and English. |
| `./CoreCode/` | Directory holding the core modules. Every file is a plug-and-play module. |
| `./CoreCode/HGFStem.py` | The HGF-Stem downsampling module, built as a dual-branch, two-stage progressive structure. |
| `./CoreCode/C3AMG.py` | The AMG unit and its C3-integrated form C3AMG (`_RepDWLite` re-parameterized depthwise convolution, `_BranchSEGate` branch-level gating, `AMG`, `_C3kAMG`, `C3AMG`). |
| `./CoreCode/Conv.py` | Collection of basic convolution modules, including `autopad`, `Conv`, `Conv2`, `LightConv`, `DWConv`, `DSConv`, `DWConvTranspose2d`, `ConvTranspose`, `Focus`, `GhostConv` and `RepConv`. |
| `./CoreCode/SPPF.py` | The SPPF (Spatial Pyramid Pooling - Fast) module. |
| `./CoreCode/C2PSA.py` | The C2PSA attention module, containing the `Attention`, `PSABlock` and `C2PSA` components. |
| `./CoreCode/Anchor-free Detection.py` | The anchor-free detection head `AnchorFreeDetect`. |
| `./CoreCode/Model_Detection.py` | Model performance evaluation script that performs inference and post-processing, reports P, R, mAP50, mAP75 and mAP50-95, and can export the results to a CSV file. |
| `./Android/` | Core code of the on-device Android deployment of the detection models. |
| `./Datasets/` | Dataset directory organised from public datasets, provided for academic research only. |
| `./Datasets/images/` | Image files. |
| `./Datasets/labels/` | Annotation files that correspond one-to-one to the images in `images`. |
| `./improve/` | Directory of the improvement experiments, holding the weights and evaluation results of the baseline model and the improved model (HAM). |
| `./improve/test subset/` | The publicly available test subset; every metric reported in the tables below is measured on this subset. |
| `./improve/test subset/images/` | 367 test-subset images, all taken from independent images split out before training. |
| `./improve/test subset/labels/` | 367 YOLO-format annotation files, corresponding one-to-one to the images. |
| `./tools/` | Directory of model conversion tools. |
| `./tools/onnx2ncnn.exe` | Converter that turns ONNX models into NCNN models for on-device deployment. |
| `./weights/` | Directory of weight files. |
| `./weights/comparison/` | Weight files of the models used in the comparison experiments, covering the n/s/m/l scales of YOLO. |

---

## 1. HGF-Stem

### 1.1 中文

HGF-Stem 采用双分支、两阶段递进式结构实现逐级下采样，最终输出为输入的 1/4 分辨率。

在每一阶段中，特征图同时送入两条并行分支。卷积分支执行深度可分离卷积完成常规空间下采样；小波分支对输入做 Haar 小波分解，将每个 2×2 邻域解耦为四个正交子带：低频结构分量（LL）以及水平、垂直、对角三个方向的高频细节分量（LH、HL、HH）。四个子带先由独立的 sigmoid 频带门控系数分别缩放，再经 1×1 卷积融合并归一化，与卷积分支的输出拼接。门控之间不设竞争约束，允许网络按任务需要整体强调或抑制某一频段，从而在降采样过程中保留并增强与病害相关的边缘与纹理响应。

选择 Haar 小波的原因有三点：其一，它是最简单的正交基，形式简洁、易于实现；其二，其 2 倍空间下采样与频带分解在同一次操作中完成，不额外引入独立的分辨率变换环节；其三，四个子带直接对应水平、垂直与对角方向的边缘响应，与病害斑点的方向性纹理高度契合。此外，小波变换本身不含任何可学习参数，模块的自适应能力全部集中于四个频带门控系数，因此在不增加额外计算开销的前提下获得了频率选择性。

### 1.2 English

HGF-Stem adopts a dual-branch, two-stage progressive architecture that downsamples the input to one quarter of its original resolution.

At each stage, the feature map is fed into two parallel branches. The convolutional branch performs depthwise separable convolution for regular spatial downsampling, whereas the wavelet branch applies a Haar wavelet decomposition that decouples every 2×2 neighbourhood into four orthogonal sub-bands: a low-frequency structural component (LL) and three high-frequency detail components oriented horizontally, vertically and diagonally (LH, HL, HH). Each sub-band is first scaled by an independent sigmoid band gate, then fused and normalized by a 1×1 convolution before being concatenated with the output of the convolutional branch. No competitive constraint is imposed among the gates, so the network is free to emphasize or suppress an entire frequency band according to the task, thereby retaining and enhancing the edge and texture responses associated with disease lesions during downsampling.

The Haar wavelet is chosen for three reasons. First, it is the simplest orthogonal basis, which keeps the implementation compact. Second, its 2× spatial downsampling and band decomposition are completed within a single operation, so no separate resolution transform is introduced. Third, the four sub-bands correspond directly to horizontal, vertical and diagonal edge responses, which match the directional texture of disease spots. Moreover, the transform contains no learnable parameters; all adaptivity resides in the four band gate coefficients, so frequency selectivity is obtained without additional computational overhead.

---

## 2. AMG

### 2.1 中文

AMG 单元以轻量化重参数化深度卷积组合 RepDWConv（Re-parameterized Depthwise Convolution）为基础构建多尺度分支，多个分支并行后经分支级门控加权、拼接融合，使同一层同时具备多个尺度的感受野。

对于指定的卷积核尺寸 K，RepDWConv 由三条并行路径求和构成：

1. 第一条路径为核尺寸 (1, K) 的水平深度卷积与核尺寸 (K, 1) 的垂直深度卷积串行级联。二者组合后的感受野与一个 K×K 二维深度卷积一致，但参数量仅约为其 2/K（K=3 时约 2/3，K=5 时约 2/5），从而以极低代价获得大感受野的轻量化建模能力。
2. 第二条路径为固定的 3×3 深度卷积，提供基础的局部感受野，保证细节信息不丢失。
3. 第三条路径为 1×1 深度卷积并采用 Dirac 初始化，构成恒等映射分支，使模块在训练初期保持平稳。

由此，RepDWConv 在训练阶段以三条并行路径的形式存在、表达能力强，推理阶段可将三条路径的卷积核与偏置合并为单个卷积，不增加部署时的开销。

### 2.2 English

The AMG unit is built on RepDWConv (Re-parameterized Depthwise Convolution), a lightweight re-parameterized depthwise composition, which serves as the basis of its multi-scale branches. Several branches run in parallel, are weighted by branch-level gates and fused by concatenation, so that one layer simultaneously covers multiple receptive fields.

For a specified kernel size K, RepDWConv is formed by summing three parallel paths:

1. The first path cascades a horizontal depthwise convolution of kernel size (1, K) with a vertical depthwise convolution of kernel size (K, 1). Their combination yields the same receptive field as a K×K two-dimensional depthwise convolution, yet requires only about 2/K of its parameters (approximately 2/3 for K=3 and 2/5 for K=5), providing large-receptive-field modelling at very low cost.
2. The second path is a fixed 3×3 depthwise convolution that supplies the basic local receptive field and preserves fine detail.
3. The third path is a 1×1 depthwise convolution with Dirac initialization, forming an identity-mapping branch that stabilizes the early stage of training.

Consequently, RepDWConv exists as three parallel paths in the training phase, where it offers strong representational capacity, and can be collapsed into a single convolution by merging the kernels and biases of the three paths for inference, leaving deployment cost unchanged.

---

## 3. 数据来源 / Data Sources

### 3.1 中文

本工作使用的数据来自 Kaggle 平台公开的甘蔗病害数据集

1. 甘蔗叶片病害基础数据集，用于叶片级病害分类与检测的模型构建与评测。来源：Nirmal Sankalana. *Sugarcane Leaf Disease Dataset* [DS/OL]. Kaggle.  https://www.kaggle.com/datasets/nirmalsankalana/sugarcane-leaf-disease-dataset
2. 甘蔗植株病害大规模数据集，用于提供更大规模、更贴近田间场景的植株级病害图像。来源：Akilesh. *Sugarcane Plant Diseases Dataset* [DS/OL]. Kaggle.  https://www.kaggle.com/datasets/akilesh253/sugarcane-plant-diseases-dataset

两个数据集的版权归原作者所有，使用时请遵循各数据集页面所列的许可条款。仓库中的 `Datasets` 目录为基于上述公开数据集整理后的图像与标注，仅用于学术研究目的。

### 3.2 English

The data used in this work come from publicly available sugarcane disease datasets on Kaggle.

1. The sugarcane leaf disease dataset, used to build and evaluate the leaf-level disease classification and detection models. Source: Nirmal Sankalana. *Sugarcane Leaf Disease Dataset* [DS/OL]. Kaggle. https://www.kaggle.com/datasets/nirmalsankalana/sugarcane-leaf-disease-dataset
2. The large-scale sugarcane plant disease dataset, which provides a larger volume of plant-level disease images closer to field conditions. Source: Akilesh. *Sugarcane Plant Diseases Dataset* [DS/OL]. Kaggle. https://www.kaggle.com/datasets/akilesh253/sugarcane-plant-diseases-dataset

Copyright of both datasets belongs to their original authors; please follow the license terms stated on each dataset page. The `Datasets` directory in this repository contains images and annotations organised from the public datasets above and is provided for academic research only.

---

## 4. 改进模型对比 / Improved Model Comparison

### 4.1 中文

为验证由 HGF-Stem 与 AMG 构成的改进模型（记为 HAM）的作用，在相同训练配置下将其与基线模型（Base）进行对比。对比所用的模型文件与评测明细均存放于 `./improve/`。

评测在 `./improve/test subset/` 提供的测试子集上完成，该子集共 367 张图像、367 个标注文件、491 个目标实例，覆盖全部 7 个类别。需要特别强调：**该子集中的图像都是在训练之前提前划分出来的独立图像，均未参与任何训练过程，也不存在于训练集中**。因此下文报告的指标反映的是模型在未见数据上的泛化能力，而非训练集上的拟合结果。

整体指标（%）：

| 模型 | P | R | F1 | mAP50 | mAP75 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 94.12 | 89.00 | 91.49 | 93.63 | 83.90 | 78.93 |
| HAM | 96.14 | 94.74 | 95.43 | 97.36 | 90.84 | 85.27 |
| 提升 | +2.02 | +5.74 | +3.95 | +3.73 | +6.94 | +6.34 |


### 4.2 English

To verify the effect of the improved model formed by HGF-Stem and AMG (denoted HAM), it is compared with the baseline model (Base) under identical training settings. The model files and evaluation details used in the comparison are stored in `./improve/`.

The evaluation is carried out on the test subset provided in `./improve/test subset/`, which contains 367 images, 367 annotation files and 491 object instances covering all 7 classes. It should be emphasised that **every image in this subset was split out as an independent image before training, took no part in any training process, and is absent from the training set**. The metrics reported below therefore reflect generalisation to unseen data rather than fitting on the training set.

Overall metrics (%):

| Model | P | R | F1 | mAP50 | mAP75 | mAP50-95 |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 94.12 | 89.00 | 91.49 | 93.63 | 83.90 | 78.93 |
| HAM | 96.14 | 94.74 | 95.43 | 97.36 | 90.84 | 85.27 |
| Gain | +2.02 | +5.74 | +3.95 | +3.73 | +6.94 | +6.34 |

---

## 5. 模型部署 / Model Deployment

### 5.1 中文

模型已在小米 17 Pro Max 智能手机（Android 17，API 37）上完成部署并测试成功。实时检测模式下，两种模型的帧率区间如下：

| 模型 | CPU 端帧率（帧/s） | GPU 端帧率（帧/s） |
| --- | --- | --- |
| Base | 3.81–22.09 | 8.69–26.53 |
| HAM | 9.82–24.37 | 15.13–32.89 |

帧率以区间形式给出，随画面内目标数量动态波动：目标数量越多，后处理与检测框绘制的开销越大，帧率相应下降。

模型转换工具存放于 `./tools/` 目录。端侧推理基于腾讯开源框架 ncnn 实现，项目地址：https://github.com/Tencent/ncnn。

安卓端部署检测模型的核心代码存放于 `./Android/` 文件夹。

需要说明的是，APP 中显示的 FPS 并不是单纯的推理耗时，而是整条处理管线的循环帧率，其时间开销覆盖图像像素格式转换、预处理（图像缩放、归一化处理等）、推理、后处理（解码、坐标还原、绘制检测框）等全部环节。此外，统计时丢弃前 10 个区间作为预热，因此显示值相对瞬时帧率存在一定滞后。计算 FPS 的代码片段如下：

```cpp
static int draw_fps(cv::Mat& rgb)
{
    float avg_fps = 0.f;
    {
        static double t0 = 0.f;
        static float fps_history[10] = {0.f};
        static int   frame_idx = 0;          
        double t1 = ncnn::get_current_time();
        if (t0 == 0.f)
        {
            t0 = t1;
            return 0;                        
        }
        frame_idx++;
        if (frame_idx <= 10)                 // 前10个区间作为预热，丢弃
        {
            t0 = t1;                       
            return 0;
        }
        float fps = 1000.f / (t1 - t0);
        t0 = t1;
        for (int i = 9; i >= 1; i--)
        {
            fps_history[i] = fps_history[i - 1];
        }
        fps_history[0] = fps;
        if (fps_history[9] == 0.f)           
        {
            return 0;
        }
        for (int i = 0; i < 10; i++)
        {
            avg_fps += fps_history[i];
        }
        avg_fps /= 10.f;
    }
    char text[32];
    sprintf(text, "FPS=%.2f", avg_fps);

    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

    int y = 0;
    int x = rgb.cols - label_size.width;

    cv::rectangle(rgb, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                    cv::Scalar(255, 255, 255), -1);

    cv::putText(rgb, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));

    return 0;
}
```

### 5.2 English

The models have been deployed and successfully tested on a Xiaomi 17 Pro Max smartphone (Android 17, API 37). In the real-time detection mode, the frame-rate ranges of the two models are as follows:

| Model | CPU frame rate (fps) | GPU frame rate (fps) |
| --- | --- | --- |
| Base | 3.81–22.09 | 8.69–26.53 |
| HAM | 9.82–24.37 | 15.13–32.89 |

The frame rates are reported as ranges because they fluctuate with the number of objects in the scene: the more objects there are, the higher the cost of post-processing and bounding-box drawing, and the lower the frame rate.

The model conversion tools are stored in `./tools/`. On-device inference is built on the open-source framework ncnn by Tencent: https://github.com/Tencent/ncnn.

The core code of the on-device Android deployment of the detection models is stored in the `./Android/` folder.

It should be noted that the FPS shown in the APP is not the pure inference time but the loop frame rate of the whole processing pipeline, whose cost covers pixel-format conversion, preprocessing (resizing, normalisation and so on), inference, and post-processing (decoding, coordinate restoration and bounding-box drawing). In addition, the first 10 intervals are discarded as warm-up, so the displayed value lags the instantaneous frame rate to some extent. The code that computes the FPS is given below:

```cpp
static int draw_fps(cv::Mat& rgb)
{
    float avg_fps = 0.f;
    {
        static double t0 = 0.f;
        static float fps_history[10] = {0.f};
        static int   frame_idx = 0;
        double t1 = ncnn::get_current_time();
        if (t0 == 0.f)
        {
            t0 = t1;
            return 0;
        }
        frame_idx++;
        if (frame_idx <= 10)                 // the first 10 intervals are warm-up and are discarded
        {
            t0 = t1;
            return 0;
        }
        float fps = 1000.f / (t1 - t0);
        t0 = t1;
        for (int i = 9; i >= 1; i--)
        {
            fps_history[i] = fps_history[i - 1];
        }
        fps_history[0] = fps;
        if (fps_history[9] == 0.f)
        {
            return 0;
        }
        for (int i = 0; i < 10; i++)
        {
            avg_fps += fps_history[i];
        }
        avg_fps /= 10.f;
    }
    char text[32];
    sprintf(text, "FPS=%.2f", avg_fps);

    int baseLine = 0;
    cv::Size label_size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);

    int y = 0;
    int x = rgb.cols - label_size.width;

    cv::rectangle(rgb, cv::Rect(cv::Point(x, y), cv::Size(label_size.width, label_size.height + baseLine)),
                    cv::Scalar(255, 255, 255), -1);

    cv::putText(rgb, text, cv::Point(x, y + label_size.height),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0));

    return 0;
}
```
