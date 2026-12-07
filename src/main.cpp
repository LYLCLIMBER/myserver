#include <optional>
#include <string>
#include <iostream>
#include <vector>
#include <string_view>
#include <cstdint>
#include <charconv>

#include <llama.h>
#include <llama-cpp.h>

#include "llama_wrapper.h"

namespace lw = llama_wrapper;

// 防止 ASAN 检查 cuda 报错
#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>

extern "C" const char* __asan_default_options()
{
  return "protect_shadow_gap=0";
}
#endif

namespace
{
struct Config {
  std::string model_path {};
  std::string prompt {"你好"};
  int ngl {99};
  int n_predict {32};
};

void log_callback(enum ggml_log_level level, const char* text, void* /* user_data */)
{
  // static：CONT 日志沿用上一条非 CONT 日志的决定
  static bool should_print {false};
  constexpr ggml_log_level target {GGML_LOG_LEVEL_ERROR};

  if (level != GGML_LOG_LEVEL_CONT) {
    should_print = (level >= target);
  }
  if (should_print) {
    std::cerr << text;
  }
}

void print_usage(char** argv)
{
  std::cerr << "\nexample usage:\n";
  std::cerr << argv[0] << "    -m model.gguf [-n n_predict] [-ngl n_gpu_layers] [-p prompt]\n\n";
}

std::optional<int32_t> string_to_int(std::string_view s)
{
  int32_t res {};
  auto [ptr, ec] {std::from_chars(s.data(), s.data() + s.size(), res)};
  if (ec == std::errc {}) {
    if (ptr == s.data() + s.size()) {
      return res;
    } else {
      std::cerr << __func__ << ": error: 这不是一个数字\n";
      return std::nullopt;
    }
  } else if (ec == std::errc::invalid_argument) {
    std::cerr << __func__ << ": error: 这不是一个数字\n";
    return std::nullopt;
  } else if (ec == std::errc::result_out_of_range) {
    std::cerr << __func__ << ": error: 数值溢出\n";
    return std::nullopt;
  } else {
    std::cerr << __func__ << ": error: 转换错误\n";
    return std::nullopt;
  }
}

std::optional<Config> parse_args(int argc, char* argv[])
{
  Config config {};
  int32_t i = 1;

  for (; i < argc; ++i) {
    // argv[i] 以空字符结尾，不用担心 sting_view 越界
    const std::string_view arg {argv[i]};
    // string_view 能够直接和字符串字面量比较
    if (arg == "-m") {
      if (i + 1 < argc) {
        config.model_path = argv[++i];
      } else {
        print_usage(argv);
        return std::nullopt;
      }
    } else if (arg == "-n") {
      if (i + 1 < argc) {
        auto n_opt {string_to_int(argv[++i])};
        if (!n_opt) {
          return std::nullopt;
        }
        if (*n_opt <= 0) {
          std::cerr << __func__ << ": error: n 只接受正整数\n";
          return std::nullopt;
        }
        config.n_predict = *n_opt;
      } else {
        print_usage(argv);
        return std::nullopt;
      }
    } else if (arg == "-ngl") {
      if (i + 1 < argc) {
        auto ngl_opt {string_to_int(argv[++i])};
        if (!ngl_opt) {
          return std::nullopt;
        }
        if (*ngl_opt < 0) {
          std::cerr << __func__ << ": error: ngl 不接受负数\n";
          return std::nullopt;
        }
        config.ngl = *ngl_opt;
      } else {
        print_usage(argv);
        return std::nullopt;
      }
    } else if (arg == "-p") {
      if (i + 1 < argc) {
        config.prompt = argv[++i];
      } else {
        print_usage(argv);
        return std::nullopt;
      }
    } else {
      print_usage(argv);
      return std::nullopt;
    }
  }
  if (config.model_path.empty()) {
    std::cerr << __func__ << ": error: 模型路径为空\n";
    return std::nullopt;
  }
  return config;
}
} // namespace

int main(int argc, char* argv[])
{
  // 解析命令行参数
  auto parse_res {parse_args(argc, argv)};
  if (!parse_res) {
    std::cerr << __func__ << ": error: 命令行参数解析失败\n";
    return 1;
  }
  const Config config {*parse_res};

  // 只打印错误日志
  // TODO: logger 是全局状态，"NOT thread safe"
  llama_log_set(log_callback, nullptr);

  const lw::LlamaBackendGuard backend_guard {};

  // 初始化模型配置和实例
  auto model_params {llama_model_default_params()};
  model_params.n_gpu_layers = config.ngl;

  const llama_model_ptr model_ptr {llama_model_load_from_file(config.model_path.c_str(), model_params)};
  auto* model {model_ptr.get()};
  if (model == nullptr) {
    std::cerr << __func__ << ": error: unable to load model\n";
    return 1;
  }
  // 模型描述只是附加信息，获取失败不影响推理
  const auto model_desc {lw::get_model_desc(model)};
  if (model_desc) {
    std::cout << "模型描述符：" << *model_desc << "\n";
  }

  if (llama_model_has_encoder(model)) {
    std::cerr << __func__ << ": error: 不支持有 encoder 的模型\n";
    return 1;
  }

  // 应用聊天模板
  auto prompt_opt {lw::apply_chat_template(model, config.prompt)};
  if (!prompt_opt) {
    return 1;
  }
  const std::string prompt {*prompt_opt};

  // 分词
  const auto* vocab {llama_model_get_vocab(model)};
  const auto tokenize_result {lw::tokenize(vocab, prompt)};
  if (!tokenize_result) {
    return 1;
  }
  const std::vector<llama_token>& prompt_tokens {*tokenize_result};
  if (prompt_tokens.empty()) {
    std::cerr << __func__ << ": error: tokenize 结果为空\n";
    return 1;
  }
  // tokenize 保证了 prompt_tokens 长度小于等于 INT32_MAX
  const int n_prompt {static_cast<int>(prompt_tokens.size())};

  // 打印 prompt
  const auto rec_prompt {lw::detokenize(vocab, prompt_tokens)};
  if (!rec_prompt) {
    return 1;
  }
  std::cerr << "prompt: " << *rec_prompt << "\n";

  // 初始化运行时配置和实例
  auto ctx_params {llama_context_default_params()};
  // TODO: 后续不应该让单次 prompt 长度动态决定 batch 大小
  ctx_params.n_batch = static_cast<uint32_t>(n_prompt);
  ctx_params.no_perf = false;
  // 最后一个 token 不送回上下文
  const int n_ctx_train {llama_model_n_ctx_train(model)};
  if (n_prompt > n_ctx_train - config.n_predict + 1) {
    std::cerr << __func__ << ": error: 上下文长度超出模型训练时的上下文长度 " << n_ctx_train << "\n";
    return 1;
  }
  ctx_params.n_ctx = static_cast<uint32_t>(n_prompt + config.n_predict - 1);
  const llama_context_ptr ctx_ptr {llama_init_from_model(model, ctx_params)};
  auto* ctx {ctx_ptr.get()};
  if (ctx == nullptr) {
    std::cerr << __func__ << ": error: 运行时实例创建失败\n";
    return 1;
  }

  // 初始化采样器
  auto sparams {llama_sampler_chain_default_params()};
  sparams.no_perf = false;
  const llama_sampler_ptr smpl_ptr {llama_sampler_chain_init(sparams)};
  auto* smpl {smpl_ptr.get()};
  const int32_t n_vocab = llama_vocab_n_tokens(vocab);
  llama_sampler_chain_add(smpl, llama_sampler_init_penalties(n_vocab, 64, 1.05f, 0.0f, 0.0f));
  llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
  llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.8f));
  llama_sampler_chain_add(smpl, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));

  // 准备第一个 batch 输入
  const llama_batch_ext_ptr batch_ptr {llama_batch_ext_init(ctx)};
  auto* batch {batch_ptr.get()};
  if (batch == nullptr) {
    std::cerr << __func__ << ": error: batch 无效\n";
    return 1;
  }
  if (!lw::batch_set_tokens(batch, prompt_tokens, 0)) {
    return 1;
  }

  // 循环输出 token
  int32_t n_tokens {n_prompt}; // 本次循环要处理的 token 数量，第一轮处理 prompt
  for (int32_t n_pos = 0; n_pos + n_tokens < n_prompt + config.n_predict;) {
    const int32_t ret {llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)};
    if (ret != 0) {
      std::cerr << __func__ << ": error: 推理失败，ret =" << ret << "\n";
      return 1;
    }
    n_pos += n_tokens;

    const llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);
    if (llama_vocab_is_eog(vocab, new_token_id)) {
      break;
    }
    auto res = lw::token_to_piece(vocab, new_token_id);
    if (!res) {
      return 1;
    }
    // flush 的时间成本和模型 token 耗时相比可以忽略
    std::cout << *res << std::flush;

    if (!lw::batch_set_tokens(batch, {&new_token_id, 1}, n_pos)) {
      return 1;
    }
    n_tokens = 1;
  }
  std::cout << "\n";

  return 0;
}
