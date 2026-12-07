# roadmap

## 整体路线图

### M0 构建工程骨架 （状态：完成）

**目标**：让项目使用 CMake 构建代码，并将项目纳入 Git 管理

**任务**
- [x] 编写 CmakeLists.txt，构建一个 hello world
- [x] 创建 git 仓库，编写 .gitignore 并同步到远程仓库
- [x] 添加许可证

**完成标准**
- 项目能够受 Cmake 和 git 管理

### M1 命令行推理（状态：完成）

**目标**：实现用命令行加载模型进行推理

**任务**
- [x] 阅读 llama.cpp/examples/simple/simple.cpp，画出流程图
- [x] 下载 Qwen2.5-3B-Instruct 的 Q4_K_M 量化版，编译 llama.cpp 跑通一次
- [x] 让 myserver 链接上 llama.cpp
- [x] 按照 simple.cpp 流程编写 main.cpp，完成推理
  - [x] s1：加载模型，然后释放
  - [x] s2：分词
  - [x] s3：创建 context 和 sample
  - [x] s4：处理 prompt，采样出一个 token
  - [x] s5：循环生成，直到遇到结束符或达到 n_predict
- [x] 加上命令行参数
- [x] greedy 采样换成采样链
- [x] 把 prompt 换成对话格式

**完成标准**
- s1：打印模型的一项信息然后正常退出
- s2：打印 token id，再用 llama_token_to_piece 把它们拼回去，结果和原来的 prompt 一致
- s3：创建成功，释放顺序正确，没有崩溃
- s4：打印出一个合理的下一个词
- s5：能够输出一整句话
- 命令行能够输入模型路径，卸载到 GPU 上的层数，预测 token 数量和 prompt；能够防御基本的错误选项，异常参数。
- 编译零警告

### M2 多轮对话 CLI 推理

实现可复用的推理引擎和多轮对话 CLI

**任务**
- [x] 使用 RAII 管理 llama 资源
- [x] 拆分库 Target 和可执行 Target；CLI 处理的放在可执行 Target，推理相关的放在库里
- [ ] 资源加载一次，执行多次推理；n_batch 固定以后，比 n_batch 长的 prompt 也要能正确处理（分块送入）
- [ ] 引擎生成 token 后回调给调用方，而不自己输出
- [ ] 多轮对话，维护 message 历史，把每轮都整段历史套入模板

**完成标准**
- 源代码中不再出现手动 free，ASAN 下编译运行无报错，零警告
- 拆分后，两个 Target 编译无警告报错。固定采样种子后，拆分前后相同输入相同输出
- 同一进程多次跑 prompt，能够正常返回推理结果
- 推理引擎不再负责输出到终端，由调用方负责
- 模型能正确引用同一对话轮的信息
- 长 prompt 要能通过分块嵌入正常处理
- 长 n_ctx 报错退出

- [ ] M3 最小 HTTP 服务

POST /completion 能够返回推理结果，GET /health 返回 OK

- [ ] M4 兼容 OpenAI 接口

能连接到现有的聊天客户端上

- [ ] M5 流式输出

能够像 ChatGPT 那样吐字输出

- [ ] M6 产品化

可能加入并发请求、配置、日志、测试等内容。

- [ ] M7 深入

自定义采样、调度和缓存等内容
