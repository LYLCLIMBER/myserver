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
  int ngl {99};
  int n_predict {32};
  int n_ctx {2048};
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
  std::cerr << argv[0] << "    -m model.gguf [-n n_predict] [-c n_ctx] [-ngl n_gpu_layers]\n\n";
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
    } else if (arg == "-c") {
      if (i + 1 < argc) {
        auto c_opt {string_to_int(argv[++i])};
        if (!c_opt) {
          return std::nullopt;
        }
        if (*c_opt <= 0) {
          std::cerr << __func__ << ": error: c 只接受正整数\n";
          return std::nullopt;
        }
        config.n_ctx = *c_opt;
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

bool inference(const std::string& prompt, llama_context* ctx, llama_sampler* smpl, llama_batch_ext* batch,
               const int n_predict)
{
  // 应用聊天模板
  const llama_model* model {llama_get_model(ctx)};
  auto prompt_opt {lw::apply_chat_template(model, prompt)};
  if (!prompt_opt) {
    return false;
  }
  const std::string prompt_tpl {*prompt_opt};

  // 分词
  const auto* vocab {llama_model_get_vocab(model)};
  const auto tokenize_result {lw::tokenize(vocab, prompt_tpl)};
  if (!tokenize_result) {
    return false;
  }
  const std::vector<llama_token>& prompt_tpl_tokens {*tokenize_result};
  if (prompt_tpl_tokens.empty()) {
    std::cerr << __func__ << ": error: tokenize 结果为空\n";
    return false;
  }
  const int n_prompt_tpl {static_cast<int>(prompt_tpl_tokens.size())};

  if (static_cast<uint32_t>(n_prompt_tpl + n_predict) > llama_n_ctx(ctx)) {
    std::cerr << __func__ << ": error: prompt + 生成长度超出上下文：" << n_prompt_tpl << " + " << n_predict << " > "
              << llama_n_ctx(ctx) << "\n";
    return false;
  }
  if (static_cast<uint32_t>(n_prompt_tpl) > llama_n_batch(ctx)) {
    std::cerr << __func__ << ": error: prompt 超出 batch 上限：" << n_prompt_tpl << " > " << llama_n_batch(ctx) << "\n";
    return false;
  }

  // 打印 prompt
  const auto rec_prompt {lw::detokenize(vocab, prompt_tpl_tokens)};
  if (!rec_prompt) {
    return false;
  }
  std::cerr << "prompt: " << *rec_prompt << "\n";

  // 清理 ctx mem cache 并 reset sampler
  llama_memory_clear(llama_get_memory(ctx), true);
  llama_sampler_reset(smpl);

  // prefill
  if (!lw::batch_set_tokens(batch, prompt_tpl_tokens, 0)) {
    return false;
  }

  // 循环输出 token
  int32_t n_tokens {n_prompt_tpl}; // 本次循环要处理的 token 数量，第一轮处理 prompt
  for (int32_t n_pos = 0; n_pos + n_tokens < n_prompt_tpl + n_predict;) {
    const int32_t ret {llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch)};
    if (ret != 0) {
      std::cerr << __func__ << ": error: 推理失败，ret =" << ret << "\n";
      return false;
    }
    n_pos += n_tokens;

    const llama_token new_token_id = llama_sampler_sample(smpl, ctx, -1);
    if (llama_vocab_is_eog(vocab, new_token_id)) {
      break;
    }
    auto res = lw::token_to_piece(vocab, new_token_id);
    if (!res) {
      return false;
    }
    // flush 的时间成本和模型 token 耗时相比可以忽略
    std::cout << *res << std::flush;

    if (!lw::batch_set_tokens(batch, {&new_token_id, 1}, n_pos)) {
      return false;
    }
    n_tokens = 1;
  }
  std::cout << "\n";
  return true;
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

  // 初始化运行时配置和实例
  auto ctx_params {llama_context_default_params()};
  // TODO: 实现 prompt 分块后 n_batch 改为独立参数
  ctx_params.n_batch = static_cast<uint32_t>(config.n_ctx);
  ctx_params.no_perf = false;
  const int n_ctx_train {llama_model_n_ctx_train(model)};
  ctx_params.n_ctx = static_cast<uint32_t>(config.n_ctx);
  if (config.n_ctx > n_ctx_train) {
    std::cerr << __func__ << ": error: 上下文长度超出模型训练时的上下文长度 " << n_ctx_train << "\n";
    return 1;
  }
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
  const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  llama_sampler_chain_add(smpl, llama_sampler_init_penalties(n_vocab, 64, 1.05f, 0.0f, 0.0f));
  llama_sampler_chain_add(smpl, llama_sampler_init_min_p(0.05f, 1));
  llama_sampler_chain_add(smpl, llama_sampler_init_temp(0.8f));
  llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));

  // 初始化batch
  const llama_batch_ext_ptr batch_ptr {llama_batch_ext_init(ctx)};
  auto* batch {batch_ptr.get()};
  if (batch == nullptr) {
    std::cerr << __func__ << ": error: batch 无效\n";
    return 1;
  }

  std::string line {};
  std::cout << "> ";
  while (std::getline(std::cin, line)) { // 用户按 Ctrl-D（EOF）时退出循环
    if (!line.empty()) {
      inference(line, ctx, smpl, batch, config.n_predict);
    }
    std::cout << "> ";
  }

  return 0;
}
