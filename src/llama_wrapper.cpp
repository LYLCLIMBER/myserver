// TODO: 库不应直接输出到终端，错误信息改为返回给调用方
#include "llama_wrapper.h"

#include <string>
#include <optional>
#include <iostream>
#include <vector>
#include <span>
#include <limits>
#include <string_view>
#include <cstdint>

#include <llama.h>

namespace llama_wrapper
{
std::optional<std::string> get_model_desc(const llama_model* model)
{
  // desc 使用 snprintf，返回本来需要写入的字符数量，缓存区为空也可成功返回。失败返回负数。
  const int32_t length {llama_model_desc(model, nullptr, 0)};

  if (length <= 0) {
    std::cerr << __func__ << ": error: 获取模型描述失败\n";
    return std::nullopt;
  }
  // snprintf 的返回长度不包括末尾 '\0'
  std::string desc(static_cast<size_t>(length) + 1, '\0');
  if (llama_model_desc(model, desc.data(), static_cast<size_t>(length) + 1) != length) {
    std::cerr << __func__ << ": error: 写入模型描述失败\n";
    return std::nullopt;
  }
  desc.resize(static_cast<size_t>(length));
  return desc;
}

std::optional<std::string> apply_chat_template(const llama_model* model, const std::string& prompt)
{
  const char* tmpl {llama_model_chat_template(model, nullptr)};
  if (tmpl == nullptr) {
    std::cerr << __func__ << ": error: 获取模板失败\n";
    return std::nullopt;
  }
  const llama_chat_message msg {.role = "user", .content = prompt.data()};
  const int32_t n_prompt {llama_chat_apply_template(tmpl, &msg, 1, true, nullptr, 0)};
  if (n_prompt < 0) {
    std::cerr << __func__ << ": error: 模板无效\n";
    return std::nullopt;
  } else if (n_prompt == 0) {
    std::cerr << __func__ << ": error: 应用模板后为空\n";
    return std::nullopt;
  }

  std::string ret {};
  ret.resize(static_cast<size_t>(n_prompt));
  if (llama_chat_apply_template(tmpl, &msg, 1, true, ret.data(), n_prompt) != n_prompt) {
    std::cerr << __func__ << ": error: 应用模板失败\n";
    return std::nullopt;
  }
  return ret;
}

std::optional<std::vector<llama_token>> tokenize(const llama_vocab* vocab, std::string_view text)
{
  // 获取 text tokenize 后的长度
  const size_t text_len {text.size()};
  if (text_len > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    std::cerr << __func__ << ": error: text 长度溢出\n";
    return std::nullopt;
  }
  // TODO: add_special 允许加入 BOS 和 EOS，parse_special 解析特殊字符串如 <|im_start|>，但可能引入提示词注入风险
  const int32_t neg_n_text {llama_tokenize(vocab, text.data(), static_cast<int32_t>(text_len), nullptr, 0, true, true)};
  if (neg_n_text > 0) {
    std::cerr << __func__ << ": error: text token 长度为负数\n";
    return std::nullopt;
  } else if (neg_n_text == INT32_MIN) {
    std::cerr << __func__ << ": error: text token 长度溢出\n";
    return std::nullopt;
  }
  const int32_t n_text {-neg_n_text};

  std::vector<llama_token> text_tokens(static_cast<size_t>(n_text));
  if (llama_tokenize(vocab, text.data(), static_cast<int32_t>(text_len), text_tokens.data(), n_text, true, true) !=
      n_text) {
    std::cerr << __func__ << ": error: tokenize 失败\n";
    return std::nullopt;
  }
  return text_tokens;
}

std::optional<std::string> token_to_piece(const llama_vocab* vocab, llama_token token)
{
  constexpr size_t init_length {128};
  std::string piece;
  piece.resize(init_length);
  const int32_t n {llama_token_to_piece(vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true)};
  if (n >= 0) {
    piece.resize(static_cast<size_t>(n));
    return piece;
  }
  if (n == INT32_MIN) {
    std::cerr << __func__ << ": error: 词元转换文本溢出\n";
    return std::nullopt;
  }
  const int32_t needed {-n};
  piece.resize(static_cast<size_t>(needed));
  if (llama_token_to_piece(vocab, token, piece.data(), needed, 0, true) != needed) {
    std::cerr << __func__ << ": error: 词元转文本失败\n";
    return std::nullopt;
  }
  return piece;
}

std::optional<std::string> detokenize(const llama_vocab* vocab, const std::vector<llama_token>& tokens)
{
  std::string res;
  for (const llama_token token : tokens) {
    const auto piece {token_to_piece(vocab, token)};
    if (!piece) {
      return std::nullopt;
    }
    res += *piece;
  }
  return res;
}

bool batch_set_tokens(llama_batch_ext* batch, std::span<const llama_token> tokens, llama_pos pos_0)
{
  llama_batch_ext_clear(batch);
  if (tokens.empty()) {
    std::cerr << __func__ << ": error: 填充 tokens 为空\n";
    return false;
  }
  int32_t idx {};
  for (size_t i {0}; i < tokens.size(); ++i) {
    idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
    if (idx < 0) {
      std::cerr << __func__ << ": error: 填充 tokens 失败，返回" << idx << "\n";
      return false;
    }
    // tokenize 保证了 tokens 长度不会超过 INT32_MAX
    const llama_pos pos {pos_0 + static_cast<llama_pos>(i)};
    if (!llama_batch_ext_set_pos(batch, idx, &pos)) {
      std::cerr << __func__ << ": error: pos 设置失败\n";
      return false;
    }
  }
  if (!llama_batch_ext_set_output_logits(batch, idx, true)) {
    std::cerr << __func__ << ": error: output logits 设置失败\n";
    return false;
  }
  return true;
}
} // namespace llama_wrapper
