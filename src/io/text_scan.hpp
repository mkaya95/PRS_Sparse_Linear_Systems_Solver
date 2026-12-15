// Walking a matrix file line by line: shared by the Matrix Market reader and the headerless triplet reader.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ssolve::text {

inline bool is_blank(char c) { return c == ' ' || c == '\t' || c == '\r'; }

inline std::string lowercase(std::string_view text) {
  std::string out(text);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) { return std::tolower(c); });
  return out;
}

// Walks a text buffer one line at a time and formats errors with the line number.
class LineReader {
 public:
  LineReader(std::string_view text, const std::string& name) : text_(text), name_(name) {}

  // Returns false at end of input.
  bool next(std::string_view& line) {
    if (position_ >= text_.size()) return false;
    const std::size_t newline = text_.find('\n', position_);
    const std::size_t end = newline == std::string_view::npos ? text_.size() : newline;
    line = text_.substr(position_, end - position_);
    position_ = end + 1;
    ++line_number_;
    return true;
  }

  // Skips blank lines and % comments.
  bool next_data(std::string_view& line) {
    while (next(line)) {
      std::size_t i = 0;
      while (i < line.size() && is_blank(line[i])) ++i;
      if (i < line.size() && line[i] != '%') return true;
    }
    return false;
  }

  [[noreturn]] void fail(const std::string& message) const {
    throw std::runtime_error(name_ + ":" + std::to_string(line_number_) + ": " + message);
  }

 private:
  std::string_view text_;
  const std::string& name_;
  std::size_t position_ = 0;
  std::size_t line_number_ = 0;
};

// Splits one line into whitespace-separated tokens, without allocating.
class Tokens {
 public:
  explicit Tokens(std::string_view line) : line_(line) {}

  bool next(std::string_view& token) {
    while (position_ < line_.size() && is_blank(line_[position_])) ++position_;
    if (position_ >= line_.size()) return false;
    const std::size_t begin = position_;
    while (position_ < line_.size() && !is_blank(line_[position_])) ++position_;
    token = line_.substr(begin, position_ - begin);
    return true;
  }

 private:
  std::string_view line_;
  std::size_t position_ = 0;
};

inline bool parse_integer(std::string_view token, std::int64_t& value) {
  std::size_t i = 0;
  const bool negative = !token.empty() && token[0] == '-';
  if (negative) i = 1;
  if (i == token.size() || token.size() - i > 18) return false;
  std::int64_t result = 0;
  for (; i < token.size(); ++i) {
    if (token[i] < '0' || token[i] > '9') return false;
    result = result * 10 + (token[i] - '0');
  }
  value = negative ? -result : result;
  return true;
}

inline bool parse_real(std::string_view token, double& value) {
  char buffer[128];  // strtod needs a terminated string, and the buffer may not be
  if (token.size() >= sizeof(buffer)) return false;
  std::memcpy(buffer, token.data(), token.size());
  buffer[token.size()] = '\0';
  char* end = nullptr;
  value = std::strtod(buffer, &end);
  return end == buffer + token.size() && std::isfinite(value);
}

inline std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) throw std::runtime_error("cannot open matrix file: " + path);
  const std::streamoff size = file.tellg();
  if (size < 0) throw std::runtime_error("cannot read matrix file: " + path);
  std::string text(static_cast<std::size_t>(size), '\0');
  file.seekg(0);
  file.read(text.data(), size);
  if (!file) throw std::runtime_error("cannot read matrix file: " + path);
  return text;
}

}  // namespace ssolve::text
