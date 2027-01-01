# Jingliu Loxi Windows 构建

在 GitHub Actions 打开 Loxi Windows，选择 Run workflow，首次选择 86。构建完成后从运行页面下载 loxi-windows-86，校验 sm86/SHA256SUMS.txt。产物保留三天。工作流使用标准 Windows 2022 主机，不执行 GPU 推理。

基于 [LocAvatar 固定提交](https://github.com/locraftapp/locavatar/tree/86a6b1be73b1b3a109edbff6094cb9ea158391ed) 的实验性修改。保留上游 BUSL 1.1 及第三方声明。This product is based on Vidu S3. 本仓库仅包含构建工具及修改，不包含模型、CUDA 运行库或镜流客户端。发布和生产使用前请检查 LICENSE、上游第三方声明及相关组件的许可条件。

- 86 对应 RTX 3090，保留 E4M3 权重和激活量化，在矩阵乘法前反量化为 BF16，禁用 CUDA Graph。实验路径需验证数值、显存和帧率。
- 89 和 120 保留原生 FP8 矩阵计算。all 依次编译三个版本。
- 每个版本都增加 jingliu:rgb24 帧管道。首次验证请先测试本地短片。Beta 2 的官方 ZIP 导入器不接受这些定制构建，SM86 还需要客户端适配。
- 构建使用 NVIDIA CUDA 12.8.1 和 cuDNN 9.10.2 的 Windows 开发文件，按 sdk.json 校验。构建过程无需账户密钥。公开工作流的源码、日志及产物可被他人读取。

实时 RGB24 模式只初始化一次参考图、VAE 和 DiT 缓存。首批 5 帧，之后每批 4 帧，使用 9 帧输入区及固定大小的噪声池。单独的短片推理保留上游流程。构建前用 CPU 测试 100000 个批次的状态推进。
