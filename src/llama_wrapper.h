#ifndef LLAMA_WRAPPER_H
#define LLAMA_WRAPPER_H

#include <string>
#include <optional>
#include <vector>
#include <span>
#include <string_view>

#include <llama.h>

namespace llama_wrapper
{
class LlamaBackendGuard {
public:
  LlamaBackendGuard()
  {
    llama_backend_init();
  }
  // 禁用拷贝构造
  LlamaBackendGuard(const LlamaBackendGuard&) = delete;
  // 禁用拷贝赋值
  LlamaBackendGuard& operator=(const LlamaBackendGuard&) = delete;
  ~LlamaBackendGuard()
  {
    llama_backend_free();
  }
};

std::optional<std::string> get_model_desc(const llama_model* model);

std::optional<std::string> apply_chat_template(const llama_model* model, const std::string& prompt);

std::optional<std::vector<llama_token>> tokenize(const llama_vocab* vocab, std::string_view text);

std::optional<std::string> token_to_piece(const llama_vocab* vocab, llama_token token);

std::optional<std::string> detokenize(const llama_vocab* vocab, const std::vector<llama_token>& tokens);

// TODO: 这里暂时只是单序列
// 清空 batch，从 pos_0 开始连续填充 token 到 batch 中，连续设置位置编码；只设置输出最后一个 token 的 logits
bool batch_set_tokens(llama_batch_ext* batch, std::span<const llama_token> tokens, llama_pos pos_0);
} // namespace llama_wrapper

#endif // LLAMA_WRAPPER_H
