// ink-server: Lightweight, zero-dependency POSIX-socket OpenAI-compatible HTTP server for inkling-metal.
//
// Usage:
//   ink-server --host 0.0.0.0 --port 8080 -m MODEL.gguf --alias inkling-2-mini [--max-ctx 4096]
//
// Endpoints:
//   GET  /health                -> 200 {"status":"ok"}
//   GET  /v1/models             -> 200 OpenAI models list
//   POST /v1/chat/completions   -> OpenAI chat completions (SSE streaming & non-streaming)
//   OPTIONS *                   -> 204 CORS preflight

#include "smol/engine.h"

#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifndef SMOL_SHADER_DIR
#define SMOL_SHADER_DIR "./shaders"
#endif

namespace {

static std::atomic<bool> g_stop_requested{false};
static std::atomic<int>  g_listen_fd{-1};
static std::atomic<uint64_t> g_req_seq{0};

static void handle_signal(int) {
    g_stop_requested.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) {
        shutdown(fd, SHUT_RDWR);
        close(fd);
    }
}

static double wall_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ============================================================================
// Minimal RFC 8259 JSON parser & string escaper (zero external dependencies)
// ============================================================================

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    bool is_null()   const { return type == Null; }
    bool is_bool()   const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array()  const { return type == Array; }
    bool is_object() const { return type == Object; }

    const JsonValue * get(const std::string & key) const {
        if (type != Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const char * s;
    size_t len;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len) {
            unsigned char c = (unsigned char) s[pos];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos;
            else break;
        }
    }

    bool parse(JsonValue & out, std::string & err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (pos != len) { err = "trailing characters after JSON value"; return false; }
        return true;
    }

    static void append_utf8(std::string & out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back((char) cp);
        } else if (cp <= 0x7FFu) {
            out.push_back((char)(0xC0u | (cp >> 6)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back((char)(0xE0u | (cp >> 12)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back((char)(0xF0u | (cp >> 18)));
            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back((char)(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t & out) {
        if (pos + 4 > len) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[pos++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string & out, std::string & err) {
        if (pos >= len || s[pos] != '"') { err = "expected '\"'"; return false; }
        ++pos;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if ((unsigned char) c < 0x20u) { err = "unescaped control character in JSON string"; return false; }
            if (c == '\\') {
                if (pos >= len) { err = "truncated escape in JSON string"; return false; }
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "invalid \\uXXXX escape"; return false; }
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos + 2 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                                pos += 2;
                                uint32_t lo = 0;
                                if (!parse_hex4(lo)) { err = "invalid low surrogate"; return false; }
                                if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                }
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: err = "unknown escape sequence"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated JSON string";
        return false;
    }

    bool parse_value(JsonValue & out, std::string & err, int depth) {
        if (depth > 64) { err = "JSON nesting too deep"; return false; }
        skip_ws();
        if (pos >= len) { err = "unexpected end of JSON"; return false; }
        char c = s[pos];
        if (c == '"') {
            out.type = JsonValue::String;
            return parse_string(out.str, err);
        }
        if (c == '{') {
            out.type = JsonValue::Object;
            out.obj.clear();
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == '}') { ++pos; return true; }
            while (pos < len) {
                skip_ws();
                std::string key;
                if (!parse_string(key, err)) return false;
                skip_ws();
                if (pos >= len || s[pos] != ':') { err = "expected ':' in object"; return false; }
                ++pos;
                JsonValue val;
                if (!parse_value(val, err, depth + 1)) return false;
                out.obj[std::move(key)] = std::move(val);
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == '}') { ++pos; return true; }
                err = "expected ',' or '}' in object";
                return false;
            }
            err = "unterminated JSON object";
            return false;
        }
        if (c == '[') {
            out.type = JsonValue::Array;
            out.arr.clear();
            ++pos;
            skip_ws();
            if (pos < len && s[pos] == ']') { ++pos; return true; }
            while (pos < len) {
                JsonValue val;
                if (!parse_value(val, err, depth + 1)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (pos < len && s[pos] == ',') { ++pos; continue; }
                if (pos < len && s[pos] == ']') { ++pos; return true; }
                err = "expected ',' or ']' in array";
                return false;
            }
            err = "unterminated JSON array";
            return false;
        }
        if (c == 't' && pos + 4 <= len && memcmp(s + pos, "true", 4) == 0) {
            out.type = JsonValue::Bool; out.b = true; pos += 4; return true;
        }
        if (c == 'f' && pos + 5 <= len && memcmp(s + pos, "false", 5) == 0) {
            out.type = JsonValue::Bool; out.b = false; pos += 5; return true;
        }
        if (c == 'n' && pos + 4 <= len && memcmp(s + pos, "null", 4) == 0) {
            out.type = JsonValue::Null; pos += 4; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char * start = s + pos;
            char * endp = nullptr;
            double v = strtod(start, &endp);
            if (endp == start || (size_t)(endp - s) > len) { err = "invalid JSON number"; return false; }
            out.type = JsonValue::Number;
            out.num = v;
            pos = (size_t)(endp - s);
            return true;
        }
        err = "unexpected character in JSON";
        return false;
    }
};

static std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out.push_back((char) c);
                }
                break;
        }
    }
    return out;
}

// ============================================================================
// UTF-8 streaming splitter & stop-string holdback buffer
// ============================================================================

// Returns the byte length of the maximal valid/complete UTF-8 prefix of `buf`,
// holding back only a trailing incomplete multi-byte UTF-8 sequence (1..3 bytes).
static size_t utf8_complete_prefix_len(const std::string & buf) {
    const size_t n = buf.size();
    if (n == 0) return 0;
    unsigned char last = (unsigned char) buf[n - 1];
    if (last < 0x80u) return n;

    // Walk back over up to 3 continuation bytes (10xxxxxx) to find the lead byte
    size_t i = n;
    int cont = 0;
    while (i > 0 && ((unsigned char) buf[i - 1] & 0xC0u) == 0x80u && cont < 3) {
        --i;
        ++cont;
    }
    if (i == 0) return n; // stray continuation bytes only: don't stall
    size_t lead_pos = i - 1;
    unsigned char lead = (unsigned char) buf[lead_pos];
    size_t need = 0;
    if ((lead & 0xE0u) == 0xC0u)      need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return n; // invalid lead byte: don't stall

    const size_t have = n - lead_pos;
    if (have < need) return lead_pos;
    return n;
}

// Sanitize any invalid UTF-8 bytes to U+FFFD so JSON output is always valid UTF-8.
static std::string utf8_sanitize(const std::string & s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0, n = s.size();
    while (i < n) {
        unsigned char c = (unsigned char) s[i];
        if (c < 0x80u) {
            out.push_back((char) c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < n && ((unsigned char) s[i + 1] & 0xC0u) == 0x80u) {
            out.append(s, i, 2);
            i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < n &&
                   ((unsigned char) s[i + 1] & 0xC0u) == 0x80u && ((unsigned char) s[i + 2] & 0xC0u) == 0x80u) {
            out.append(s, i, 3);
            i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < n &&
                   ((unsigned char) s[i + 1] & 0xC0u) == 0x80u && ((unsigned char) s[i + 2] & 0xC0u) == 0x80u &&
                   ((unsigned char) s[i + 3] & 0xC0u) == 0x80u) {
            out.append(s, i, 4);
            i += 4;
        } else {
            out.append("\xEF\xBF\xBD"); // U+FFFD
            ++i;
        }
    }
    return out;
}

// ============================================================================
// POSIX socket HTTP/1.1 helpers
// ============================================================================

static bool send_all(int fd, const char * data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t w = send(fd, data + sent, len - sent, 0);
        if (w <= 0) return false;
        sent += (size_t) w;
    }
    return true;
}

static bool send_str(int fd, const std::string & s) {
    return send_all(fd, s.data(), s.size());
}

static std::string to_lower_ascii(std::string s) {
    for (char & c : s) c = (char) std::tolower((unsigned char) c);
    return s;
}

static std::string trim_ascii(const std::string & s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::map<std::string, std::string> headers; // lowercased keys
    std::string body;
};

static bool decode_chunked_body(int fd, std::string & buf, std::string & out_body, size_t max_bytes) {
    out_body.clear();
    size_t off = 0;
    auto ensure_bytes = [&](size_t want) -> bool {
        char tmp[8192];
        while (buf.size() - off < want) {
            ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t) r);
            if (buf.size() > max_bytes + 65536) return false;
        }
        return true;
    };
    while (true) {
        size_t crlf = std::string::npos;
        while ((crlf = buf.find("\r\n", off)) == std::string::npos) {
            char tmp[4096];
            ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t) r);
            if (buf.size() > max_bytes + 65536) return false;
        }
        std::string size_line = buf.substr(off, crlf - off);
        size_t semi = size_line.find(';');
        if (semi != std::string::npos) size_line.resize(semi);
        size_line = trim_ascii(size_line);
        char * endp = nullptr;
        unsigned long long chunk_len = strtoull(size_line.c_str(), &endp, 16);
        if (endp == size_line.c_str()) return false;
        off = crlf + 2;
        if (chunk_len == 0) {
            return true;
        }
        if (out_body.size() + chunk_len > max_bytes) return false;
        if (!ensure_bytes((size_t) chunk_len + 2)) return false;
        out_body.append(buf, off, (size_t) chunk_len);
        off += (size_t) chunk_len + 2; // skip trailing \r\n
        if (off > 65536) {
            buf.erase(0, off);
            off = 0;
        }
    }
}

static bool read_http_request(int fd, HttpRequest & req, size_t max_body_bytes = 16u * 1024u * 1024u) {
    std::string raw;
    raw.reserve(4096);
    char tmp[8192];
    size_t hdr_end = std::string::npos;
    while (true) {
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end != std::string::npos) break;
        if (raw.size() > 65536) return false;
        ssize_t r = recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        raw.append(tmp, (size_t) r);
    }

    const std::string hdr_block = raw.substr(0, hdr_end);
    std::string leftover = raw.substr(hdr_end + 4);

    size_t line_end = hdr_block.find("\r\n");
    std::string req_line = (line_end == std::string::npos) ? hdr_block : hdr_block.substr(0, line_end);
    {
        std::istringstream iss(req_line);
        std::string version;
        if (!(iss >> req.method >> req.target >> version)) return false;
    }
    size_t qpos = req.target.find('?');
    req.path = (qpos == std::string::npos) ? req.target : req.target.substr(0, qpos);

    if (line_end != std::string::npos) {
        size_t p = line_end + 2;
        while (p < hdr_block.size()) {
            size_t nxt = hdr_block.find("\r\n", p);
            std::string line = (nxt == std::string::npos) ? hdr_block.substr(p) : hdr_block.substr(p, nxt - p);
            size_t col = line.find(':');
            if (col != std::string::npos) {
                std::string k = to_lower_ascii(trim_ascii(line.substr(0, col)));
                std::string v = trim_ascii(line.substr(col + 1));
                req.headers[k] = v;
            }
            if (nxt == std::string::npos) break;
            p = nxt + 2;
        }
    }

    auto exp_it = req.headers.find("expect");
    if (exp_it != req.headers.end() && to_lower_ascii(exp_it->second).find("100-continue") != std::string::npos) {
        send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    auto te_it = req.headers.find("transfer-encoding");
    if (te_it != req.headers.end() && to_lower_ascii(te_it->second).find("chunked") != std::string::npos) {
        return decode_chunked_body(fd, leftover, req.body, max_body_bytes);
    }

    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        content_len = (size_t) strtoull(cl_it->second.c_str(), nullptr, 10);
        if (content_len > max_body_bytes) return false;
    }
    req.body = std::move(leftover);
    while (req.body.size() < content_len) {
        ssize_t r = recv(fd, tmp, std::min(sizeof(tmp), content_len - req.body.size()), 0);
        if (r <= 0) return false;
        req.body.append(tmp, (size_t) r);
    }
    if (req.body.size() > content_len) req.body.resize(content_len);
    return true;
}

static const char * CORS_HEADERS =
    "Access-Control-Allow-Origin: *\r\n"
    "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
    "Access-Control-Allow-Headers: Content-Type, Authorization, X-Requested-With, Accept\r\n";

static void send_json_response(int fd, int status, const char * reason, const std::string & json_body) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "%s"
        "Connection: close\r\n"
        "\r\n",
        status, reason, json_body.size(), CORS_HEADERS);
    if (n > 0) send_all(fd, hdr, (size_t) n);
    send_str(fd, json_body);
}

static void send_error_json(int fd, int status, const char * reason, const std::string & msg, const char * type = "invalid_request_error") {
    std::string body = "{\"error\":{\"message\":\"" + json_escape(msg) +
                       "\",\"type\":\"" + std::string(type) + "\",\"code\":null}}";
    send_json_response(fd, status, reason, body);
}

static bool send_sse_headers(int fd) {
    std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\n"
        "X-Accel-Buffering: no\r\n"
        + std::string(CORS_HEADERS) +
        "Connection: close\r\n"
        "\r\n";
    return send_str(fd, hdr);
}

// ============================================================================
// Chat template compatibility helper (supports both .prompt.str() and std::string)
// ============================================================================

template <typename T>
static auto chat_prompt_to_string(const T & p, int) -> decltype(p.str()) {
    return p.str();
}

template <typename T>
static std::string chat_prompt_to_string(const T & p, long) {
    return std::string(p);
}

// ============================================================================
// Sampling & lossless speculative verification
// ============================================================================

struct SampleConfig {
    float   temperature    = 0.7f;
    float   top_p          = 0.95f;
    int     top_k          = 0;
    float   repeat_penalty = 1.05f;
    int64_t seed           = -1;
};

struct TargetDist {
    bool greedy = true;
    int32_t argmax_tok = 0;
    std::vector<std::pair<float, int32_t>> probs; // descending, normalized to sum=1.0
};

static TargetDist build_target_dist(
        const float * logits,
        int n_vocab,
        const SampleConfig & cfg,
        const std::vector<int32_t> & recent_toks) {
    TargetDist d;
    std::unordered_map<int32_t, float> pen_adj;
    if (cfg.repeat_penalty > 1.0001f && !recent_toks.empty()) {
        const size_t start = recent_toks.size() > 64 ? recent_toks.size() - 64 : 0;
        for (size_t i = start; i < recent_toks.size(); ++i) {
            int32_t t = recent_toks[i];
            // Never penalize special/control tokens (Inkling specials start at 199999)
            if (t >= 0 && t < n_vocab && t < 199999 && pen_adj.find(t) == pen_adj.end()) {
                float v = logits[t];
                pen_adj[t] = (v > 0.0f) ? (v / cfg.repeat_penalty) : (v * cfg.repeat_penalty);
            }
        }
    }
    auto get_logit = [&](int v) -> float {
        if (!pen_adj.empty()) {
            auto it = pen_adj.find(v);
            if (it != pen_adj.end()) return it->second;
        }
        return logits[v];
    };

    int best = 0;
    float mx = get_logit(0);
    for (int v = 1; v < n_vocab; ++v) {
        float lv = get_logit(v);
        if (lv > mx) { mx = lv; best = v; }
    }
    d.argmax_tok = best;

    if (cfg.temperature <= 1e-5f) {
        d.greedy = true;
        return d;
    }

    d.greedy = false;
    const float inv_t = 1.0f / cfg.temperature;
    const float cutoff = mx - 18.0f * cfg.temperature; // exp(-18) ~ 1.5e-8
    d.probs.reserve(256);
    for (int v = 0; v < n_vocab; ++v) {
        float lv = get_logit(v);
        if (lv >= cutoff) {
            d.probs.push_back({lv, v});
        }
    }
    if (d.probs.empty()) {
        d.greedy = true;
        return d;
    }

    const size_t max_cand = (cfg.top_k > 0) ? (size_t) cfg.top_k : (size_t) 4096;
    if (d.probs.size() > max_cand) {
        std::nth_element(d.probs.begin(), d.probs.begin() + (ptrdiff_t) max_cand, d.probs.end(),
                         [](const auto & a, const auto & b) { return a.first > b.first; });
        d.probs.resize(max_cand);
    }
    std::sort(d.probs.begin(), d.probs.end(),
              [](const auto & a, const auto & b) { return a.first > b.first; });

    double sum = 0.0;
    for (auto & kv : d.probs) {
        kv.first = std::exp((kv.first - mx) * inv_t);
        sum += kv.first;
    }
    if (sum <= 0.0) {
        d.greedy = true;
        d.probs.clear();
        return d;
    }
    const float inv_sum = (float)(1.0 / sum);
    for (auto & kv : d.probs) kv.first *= inv_sum;

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (; keep < d.probs.size(); ++keep) {
            cum += d.probs[keep].first;
            if (cum >= (double) cfg.top_p) { ++keep; break; }
        }
        keep = std::max<size_t>(1, std::min(keep, d.probs.size()));
        d.probs.resize(keep);
        double renorm = 0.0;
        for (const auto & kv : d.probs) renorm += kv.first;
        const float inv_r = (float)(1.0 / std::max(renorm, 1e-30));
        for (auto & kv : d.probs) kv.first *= inv_r;
    }
    return d;
}

static int32_t sample_from_dist(const TargetDist & d, std::mt19937_64 & rng) {
    if (d.greedy || d.probs.empty()) return d.argmax_tok;
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    const double u = uni(rng);
    double cdf = 0.0;
    for (const auto & kv : d.probs) {
        cdf += kv.first;
        if (u < cdf) return kv.second;
    }
    return d.probs.back().second;
}

// Lossless speculative verification against a deterministic draft proposal `draft_tok` (Q = delta_{draft_tok}):
//   Accept with probability P(draft_tok); if rejected, sample from P restricted to x != draft_tok.
//   Marginal output distribution is identically P for every token (greedy and temperature > 0 alike).
static std::pair<bool, int32_t> verify_draft_token(
        const TargetDist & d,
        int32_t draft_tok,
        std::mt19937_64 & rng) {
    if (d.greedy || d.probs.empty()) {
        if (draft_tok == d.argmax_tok) return {true, draft_tok};
        return {false, d.argmax_tok};
    }
    double p_draft = 0.0;
    for (const auto & kv : d.probs) {
        if (kv.second == draft_tok) { p_draft = kv.first; break; }
    }
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    if (p_draft > 0.0 && uni(rng) < p_draft) {
        return {true, draft_tok};
    }
    const double rem = 1.0 - p_draft;
    if (rem <= 1e-12) return {true, draft_tok};
    const double u2 = uni(rng) * rem;
    double cdf = 0.0;
    int32_t fallback = d.argmax_tok;
    for (const auto & kv : d.probs) {
        if (kv.second == draft_tok) continue;
        fallback = kv.second;
        cdf += kv.first;
        if (u2 < cdf) return {false, kv.second};
    }
    return {false, fallback};
}

// ============================================================================
// Server state & OpenAI request structures
// ============================================================================

struct ChatMessage {
    std::string role;
    std::string content;
};

struct ChatCompletionRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    std::vector<common_chat_msg>  oai_messages;
    std::vector<common_chat_tool> oai_tools;
    common_chat_tool_choice       tool_choice = COMMON_CHAT_TOOL_CHOICE_AUTO;
    bool   parallel_tool_calls = true;
    bool   has_oai_parsed      = false;
    bool   stream              = false;
    bool   include_usage       = false;
    int    max_tokens          = 8192;
    std::string reasoning_effort;       // empty = derive from model alias
    bool   enable_thinking     = true;
    bool   separate_reasoning  = true;
    SampleConfig sample;
    std::vector<std::string> stop;
};

struct ServerConfig {
    std::string host          = "0.0.0.0";
    int         port          = 8080;
    std::string model_path;
    std::string tok_path;
    std::string alias         = "qwen4-35b-a3b";
    std::string shader_dir    = SMOL_SHADER_DIR;
    std::string chat_template;
    int         max_ctx       = 16384;
    int         ubatch        = 512;
    size_t      cache_mib     = 2800;
    int         io_threads    = 12;
    bool        verbose       = true;
};

struct ServerState {
    ServerConfig cfg;
    smol::Engine eng;
    llama_model * lmodel = nullptr;
    const llama_vocab * vocab = nullptr;
    common_chat_templates_ptr chat_tmpls;
    const char * raw_chat_tmpl = nullptr;

    std::mutex infer_mu;
    std::vector<int32_t> cached_tokens; // exact tokens currently resident in eng's KV/conv cache
    smol::StateSnapshot  sys_kv;        // bit-exact KV+recurrent checkpoint of system+tools prefix for instant new-chat TTFT
    std::vector<int32_t> sys_tokens;
    int64_t created_ts = 0;

    std::string format_chat_prompt_fallback(const std::vector<ChatMessage> & messages) const {
        // 1. Fallback: GGUF native llama_model_chat_template() via llama_chat_apply_template()
        const char * tmpl = cfg.chat_template.empty() ? raw_chat_tmpl : cfg.chat_template.c_str();
        if (tmpl && tmpl[0] != '\0') {
            std::vector<llama_chat_message> c_msgs;
            c_msgs.reserve(messages.size());
            for (const auto & m : messages) {
                c_msgs.push_back({m.role.c_str(), m.content.c_str()});
            }
            std::vector<char> buf(std::max<size_t>(4096, messages.size() * 256));
            int32_t n = llama_chat_apply_template(tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), (int32_t) buf.size());
            if (n > (int32_t) buf.size()) {
                buf.resize((size_t) n + 1);
                n = llama_chat_apply_template(tmpl, c_msgs.data(), c_msgs.size(), true, buf.data(), (int32_t) buf.size());
            }
            if (n > 0) {
                return std::string(buf.data(), (size_t) n);
            }
        }

        // 2. Final fallback if GGUF template is missing or unrecognized: ChatML
        std::string out;
        for (const auto & m : messages) {
            out += "<|im_start|>";
            out += m.role;
            out += "\n";
            out += m.content;
            out += "<|im_end|>\n";
        }
        out += "<|im_start|>assistant\n";
        return out;
    }

    std::vector<int32_t> tokenize_prompt(const std::string & text) const {
        if (text.empty()) return {};
        std::vector<llama_token> toks(text.size() + 32);
        // Match golden.cpp: add_special=false (template supplies BOS/specials), parse_special=true
        int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                                   toks.data(), (int32_t) toks.size(), false, true);
        if (n < 0) {
            toks.resize((size_t)(-n));
            n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(),
                               toks.data(), (int32_t) toks.size(), false, true);
        }
        if (n < 0) return {};
        toks.resize((size_t) n);
        return std::vector<int32_t>(toks.begin(), toks.end());
    }

    std::string token_to_piece(int32_t tok, bool special = false) const {
        char stack_buf[64];
        int32_t n = llama_token_to_piece(vocab, (llama_token) tok, stack_buf, (int32_t) sizeof(stack_buf), 0, special);
        if (n >= 0) {
            return std::string(stack_buf, (size_t) n);
        }
        std::string big((size_t)(-n), '\0');
        int32_t n2 = llama_token_to_piece(vocab, (llama_token) tok, &big[0], (int32_t) big.size(), 0, special);
        if (n2 < 0) return {};
        big.resize((size_t) n2);
        return big;
    }
};

static bool parse_chat_request(const std::string & body, const ServerConfig & cfg,
                               ChatCompletionRequest & req, std::string & err) {
    JsonValue root;
    JsonParser parser{body.data(), body.size(), 0};
    if (!parser.parse(root, err)) return false;
    if (!root.is_object()) { err = "request body must be a JSON object"; return false; }

    req.model = cfg.alias;
    if (const JsonValue * mv = root.get("model"); mv && mv->is_string() && !mv->str.empty()) {
        req.model = mv->str;
    }
    if (const JsonValue * sv = root.get("stream"); sv && sv->is_bool()) {
        req.stream = sv->b;
    }
    if (const JsonValue * so = root.get("stream_options"); so && so->is_object()) {
        if (const JsonValue * iu = so->get("include_usage"); iu && iu->is_bool()) {
            req.include_usage = iu->b;
        }
    }
    if (const JsonValue * mt = root.get("max_tokens"); mt && mt->is_number()) {
        req.max_tokens = (int) mt->num;
    } else if (const JsonValue * mct = root.get("max_completion_tokens"); mct && mct->is_number()) {
        req.max_tokens = (int) mct->num;
    } else {
        req.max_tokens = std::min(8192, std::max(1024, cfg.max_ctx - 512));
    }
    req.max_tokens = std::max(1, std::min(req.max_tokens, cfg.max_ctx));

    if (const JsonValue * tv = root.get("temperature"); tv && tv->is_number()) {
        req.sample.temperature = (float) std::max(0.0, tv->num);
    }
    if (const JsonValue * tp = root.get("top_p"); tp && tp->is_number()) {
        req.sample.top_p = (float) std::max(1e-4, std::min(1.0, tp->num));
    }
    if (const JsonValue * tk = root.get("top_k"); tk && tk->is_number()) {
        req.sample.top_k = std::max(0, (int) tk->num);
    }
    if (const JsonValue * rp = root.get("repeat_penalty"); rp && rp->is_number()) {
        req.sample.repeat_penalty = (float) std::max(1.0, rp->num);
    } else if (const JsonValue * rp2 = root.get("repetition_penalty"); rp2 && rp2->is_number()) {
        req.sample.repeat_penalty = (float) std::max(1.0, rp2->num);
    }
    if (const JsonValue * sd = root.get("seed"); sd && sd->is_number()) {
        req.sample.seed = (int64_t) sd->num;
    }
    if (const JsonValue * ptc = root.get("parallel_tool_calls"); ptc && ptc->is_bool()) {
        req.parallel_tool_calls = ptc->b;
    }

    // Reasoning effort & thinking toggle:
    //   - Model alias shortcuts: "*-nothink" ALWAYS disables thinking (0.0), even if UI sends a default slider value
    //   - "*-high" defaults to 0.9, standard alias defaults to 0.2 (low — fast, crisp thoughts)
    //   - Explicit request "reasoning_effort" or "reasoning": {"effort": "..."} overrides non-nothink aliases
    const bool model_is_nothink = (req.model.size() >= 8 && req.model.compare(req.model.size() - 8, 8, "-nothink") == 0);
    const bool model_is_high    = (req.model.size() >= 5 && req.model.compare(req.model.size() - 5, 5, "-high") == 0);
    if (model_is_nothink) {
        req.reasoning_effort = "0.0";
        req.enable_thinking = false;
    } else if (model_is_high) {
        req.reasoning_effort = "0.9";
        req.enable_thinking = true;
    } else {
        req.reasoning_effort = "0.2";
        req.enable_thinking = true;
    }
    auto apply_effort = [&](const JsonValue * ev) {
        if (!ev || model_is_nothink) return;
        if (ev->is_string() && !ev->str.empty()) {
            req.reasoning_effort = "\"" + json_escape(ev->str) + "\"";
            if (ev->str == "none" || ev->str == "0" || ev->str == "0.0") req.enable_thinking = false;
            else req.enable_thinking = true;
        } else if (ev->is_number()) {
            double v = std::max(0.0, std::min(0.99, ev->num));
            char b[32];
            snprintf(b, sizeof(b), "%.2f", v);
            req.reasoning_effort = b;
            req.enable_thinking = (v > 0.0);
        }
    };
    apply_effort(root.get("reasoning_effort"));
    if (const JsonValue * rv = root.get("reasoning"); rv && rv->is_object()) {
        apply_effort(rv->get("effort"));
    }
    if (const JsonValue * et = root.get("enable_thinking"); et && et->is_bool()) {
        req.enable_thinking = model_is_nothink ? false : et->b;
        if (!req.enable_thinking) req.reasoning_effort = "0.0";
    }

    if (const JsonValue * st = root.get("stop")) {
        if (st->is_string() && !st->str.empty()) {
            req.stop.push_back(st->str);
        } else if (st->is_array()) {
            for (const auto & item : st->arr) {
                if (item.is_string() && !item.str.empty()) req.stop.push_back(item.str);
            }
        }
    }

    const JsonValue * msgs = root.get("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) {
        err = "missing or empty 'messages' array";
        return false;
    }
    for (const auto & item : msgs->arr) {
        if (!item.is_object()) { err = "each message must be an object"; return false; }
        const JsonValue * rv = item.get("role");
        if (!rv || !rv->is_string()) { err = "message missing string 'role'"; return false; }
        ChatMessage m;
        m.role = rv->str;
        const JsonValue * cv = item.get("content");
        if (cv) {
            if (cv->is_string()) {
                m.content = cv->str;
            } else if (cv->is_array()) {
                for (const auto & part : cv->arr) {
                    if (!part.is_object()) continue;
                    const JsonValue * tv = part.get("text");
                    if (tv && tv->is_string()) {
                        if (!m.content.empty()) m.content.push_back('\n');
                        m.content += tv->str;
                    }
                }
            }
        }
        req.messages.push_back(std::move(m));
    }

    // Parse full OpenAI messages (with tool_calls, role=tool, reasoning_content) + tools via llama-common
    try {
        common_json cj = common_json::parse(body);
        if (cj.is_object() && cj.contains("messages") && cj.at("messages").is_array()) {
            // Sanitize non-text multimodal parts (e.g., inline matplotlib image_url returned by MCP tools)
            // because ink-server is text-only and avoids emitting unused vision placeholder tokens.
            for (auto & msg : cj.at("messages")) {
                if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) continue;
                for (auto & part : msg.at("content")) {
                    if (!part.is_object() || !part.contains("type") || !part.at("type").is_string()) continue;
                    const std::string pt = part.at("type").get<std::string>();
                    if (pt == "image_url" || pt == "image" || pt == "input_image") {
                        part = common_json::object({{"type", "text"}, {"text", "[Image rendered inline in UI]"}});
                    }
                }
            }
            req.oai_messages = common_chat_msgs_parse_oaicompat(cj.at("messages"));
            if (cj.contains("tools") && cj.at("tools").is_array() && !cj.at("tools").empty()) {
                req.oai_tools = common_chat_tools_parse_oaicompat(cj.at("tools"));
                if (cj.contains("tool_choice") && !cj.at("tool_choice").is_null()) {
                    req.tool_choice = common_chat_tool_choice_parse_oaicompat(cj.at("tool_choice"), req.oai_tools);
                }
            }
            req.has_oai_parsed = true;
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "[ink-server] common_chat_parse_oaicompat warning: %s (using basic messages)\n", e.what());
    }
    return true;
}

static std::string build_tool_call_delta_json(size_t index, const common_chat_tool_call & tc, bool include_header) {
    std::string out = "{\"tool_calls\":[{\"index\":" + std::to_string(index);
    if (include_header) {
        out += ",\"id\":\"" + json_escape(tc.id) + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
               json_escape(tc.name) + "\",\"arguments\":\"" + json_escape(tc.arguments) + "\"}";
    } else {
        out += ",\"function\":{\"arguments\":\"" + json_escape(tc.arguments) + "\"}";
    }
    out += "}]}";
    return out;
}

// ============================================================================
// Chat completion execution (prefix KV-cache reuse + DSpark/spec + SSE/JSON)
// ============================================================================

static void handle_chat_completions(int client_fd, ServerState & st, const HttpRequest & http_req) {
    ChatCompletionRequest req;
    std::string parse_err;
    if (!parse_chat_request(http_req.body, st.cfg, req, parse_err)) {
        send_error_json(client_fd, 400, "Bad Request", parse_err);
        return;
    }

    // Build common_chat_session (parses native Inkling <|content_thinking|>, <|content_text|>,
    // and <|content_invoke_tool_json|> tool calls via llama.cpp's parsers/inkling.cpp!)
    bool use_chat_session = false;
    bool prefilled_nothink = false;
    common_chat_session chat_session;
    std::string prompt_text;
    if (st.chat_tmpls) {
        try {
            common_chat_templates_inputs in;
            if (req.has_oai_parsed && !req.oai_messages.empty()) {
                in.messages = req.oai_messages;
            } else {
                in.messages.reserve(req.messages.size());
                for (const auto & m : req.messages) {
                    common_chat_msg cm;
                    cm.role = m.role;
                    cm.content = m.content;
                    in.messages.push_back(std::move(cm));
                }
            }
            in.tools = req.oai_tools;
            in.tool_choice = req.tool_choice;
            in.parallel_tool_calls = req.parallel_tool_calls;
            in.add_generation_prompt = true;
            in.use_jinja = true;
            in.enable_thinking = req.enable_thinking;
            in.reasoning_format = req.separate_reasoning ? COMMON_REASONING_FORMAT_DEEPSEEK : COMMON_REASONING_FORMAT_NONE;
            if (!req.reasoning_effort.empty()) {
                std::string eff = req.reasoning_effort;
                if (st.eng.arch_name() == "qwen4exp") {
                    if (!req.enable_thinking || eff == "none" || eff == "off" || eff == "0.0") eff = "\"off\"";
                    else if (eff == "minimal" || eff == "low") eff = "\"low\"";
                    else if (eff == "max" || eff == "xhigh")   eff = "\"xhigh\"";
                    else                                       eff = "\"high\"";
                }
                in.chat_template_kwargs["reasoning_effort"] = eff;
            }

            chat_session = common_chat_session(st.chat_tmpls.get(), st.vocab, in);
            prompt_text = chat_prompt_to_string(chat_session.prompt(), 0);
            if (!prompt_text.empty()) {
                use_chat_session = true;
                for (const auto & s : chat_session.additional_stops()) {
                    if (!s.empty()) req.stop.push_back(s);
                }
                // When thinking is explicitly disabled ("none" / -nothink) and no tools are active,
                // prefill the architecture's no-think header so the model skips thinking 100% of the time.
                if (!req.enable_thinking && req.oai_tools.empty()) {
                    if (prompt_text.find("<|message_user|>") != std::string::npos) {
                        prompt_text += "<|message_model|><|content_text|>";
                        prefilled_nothink = true;
                    } else if (prompt_text.find("<|im_start|>assistant\n") != std::string::npos &&
                               prompt_text.find("</think>") == std::string::npos) {
                        prompt_text += "<think>\n\n</think>\n\n";
                        prefilled_nothink = true;
                    }
                }
            }
        } catch (const std::exception & e) {
            fprintf(stderr, "[ink-server] common_chat_session init warning: %s (falling back)\n", e.what());
        } catch (...) {
            fprintf(stderr, "[ink-server] common_chat_session init unknown exception (falling back)\n");
        }
    }
    if (!use_chat_session) {
        prompt_text = st.format_chat_prompt_fallback(req.messages);
    }

    const std::vector<int32_t> prompt_tokens = st.tokenize_prompt(prompt_text);
    if (prompt_tokens.empty()) {
        send_error_json(client_fd, 400, "Bad Request", "prompt tokenized to 0 tokens");
        return;
    }
    if ((int) prompt_tokens.size() >= st.cfg.max_ctx) {
        send_error_json(client_fd, 400, "Bad Request",
            "prompt length (" + std::to_string(prompt_tokens.size()) +
            ") exceeds max_ctx (" + std::to_string(st.cfg.max_ctx) + ")",
            "invalid_request_error");
        return;
    }

    const uint64_t seq = ++g_req_seq;
    const int64_t created = (int64_t) std::time(nullptr);
    const std::string req_id = "chatcmpl-" + std::to_string(created) + "-" + std::to_string(seq);
    const std::string resp_model = req.model.empty() ? st.cfg.alias : req.model;

    // Serialize engine access under one mutex + fresh ObjC autorelease pool per request
    std::lock_guard<std::mutex> lock(st.infer_mu);
    @autoreleasepool {
        auto socket_closed = [](int fd) -> bool {
            char b = 0;
            ssize_t r = recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
            return (r == 0);
        };
        if (socket_closed(client_fd)) {
            fprintf(stderr, "[ink-server] POST %s model=%s aborted before prefill (client disconnected)\n",
                    http_req.path.c_str(), resp_model.c_str());
            return;
        }

        // 1. Prefix KV-cache reuse check + transient KV preservation for background/utility calls
        //    (e.g. LibreChat titleConvo & memory.agent calls on *-nothink won't wipe the active chat's KV cache!)
        size_t reused = 0;
        const bool exact_prefix = !st.cached_tokens.empty() &&
                                  st.cached_tokens.size() == (size_t) st.eng.pos() &&
                                  st.cached_tokens.size() < prompt_tokens.size() &&
                                  std::equal(st.cached_tokens.begin(), st.cached_tokens.end(), prompt_tokens.begin());

        struct KVPreserveGuard {
            ServerState & st;
            bool active = false;
            smol::StateSnapshot snap;
            std::vector<int32_t> saved_tokens;
            ~KVPreserveGuard() {
                if (active) {
                    st.eng.restore_state(snap);
                    st.cached_tokens = std::move(saved_tokens);
                }
            }
        } kv_guard{st};

        bool sys_kv_hit = false;
        size_t sys_kv_saved = 0;
        size_t sys_save_split = 0; // if > 0, save sys_kv right after prefilling [0..sys_save_split)

        if (exact_prefix) {
            reused = st.cached_tokens.size();
        } else {
            const bool is_nothink_model = (resp_model.size() >= 8 && resp_model.compare(resp_model.size() - 8, 8, "-nothink") == 0);
            const bool is_short_side = (prompt_tokens.size() < 256 && prompt_tokens.size() * 2 < st.cached_tokens.size());
            const bool is_utility_nothink = is_nothink_model && (prompt_tokens.size() < 256);
            const bool should_preserve = !st.cached_tokens.empty() &&
                                         st.cached_tokens.size() == (size_t) st.eng.pos() &&
                                         st.cached_tokens.size() >= 64 &&
                                         (is_utility_nothink || is_short_side);
            if (should_preserve) {
                st.eng.save_state(kv_guard.snap);
                kv_guard.saved_tokens = st.cached_tokens;
                kv_guard.active = true;
                st.eng.reset();
                st.cached_tokens.clear();
            } else if (!st.sys_tokens.empty() &&
                       st.sys_tokens.size() < prompt_tokens.size() &&
                       std::equal(st.sys_tokens.begin(), st.sys_tokens.end(), prompt_tokens.begin())) {
                // New chat / regenerate sharing the same system + tool-schema prefix: restore bit-exact KV+recurrent in ~2ms!
                st.eng.restore_state(st.sys_kv);
                st.cached_tokens = st.sys_tokens;
                reused = st.sys_tokens.size();
                sys_kv_hit = true;
            } else {
                st.eng.reset();
                st.cached_tokens.clear();
                // Check if this prompt has a substantial system+tool prefix before first user turn to checkpoint
                size_t u_pos = std::string::npos;
                if (!is_utility_nothink) {
                    u_pos = prompt_text.find("<|message_user|>");
                    if (u_pos == std::string::npos) u_pos = prompt_text.find("<|im_start|>user\n");
                }
                if (u_pos != std::string::npos && u_pos > 0) {
                    const std::vector<int32_t> cand_sys = st.tokenize_prompt(prompt_text.substr(0, u_pos));
                    if (cand_sys.size() >= 64 && cand_sys.size() <= 2048 && cand_sys.size() < prompt_tokens.size() &&
                        std::equal(cand_sys.begin(), cand_sys.end(), prompt_tokens.begin())) {
                        sys_save_split = cand_sys.size();
                    }
                }
            }
        }

        // Chunked prefill with client-disconnect check between ubatches (and optional sys_kv checkpoint split)
        const size_t n_prefill = prompt_tokens.size() - reused;
        const double t_pf0 = wall_now();
        const float * lg = nullptr;
        size_t pf_done = 0;
        const size_t pf_step = (size_t) std::max(64, st.cfg.ubatch);
        while (pf_done < n_prefill) {
            if (pf_done > 0 && socket_closed(client_fd)) {
                fprintf(stderr, "[ink-server] POST %s model=%s aborted mid-prefill (%zu/%zu tok)\n",
                        http_req.path.c_str(), resp_model.c_str(), pf_done, n_prefill);
                if (!kv_guard.active) {
                    st.eng.reset();
                    st.cached_tokens.clear();
                }
                return;
            }
            size_t chunk = std::min(pf_step, n_prefill - pf_done);
            bool save_here = false;
            if (sys_save_split > 0 && reused == 0 && pf_done < sys_save_split && pf_done + chunk >= sys_save_split) {
                chunk = sys_save_split - pf_done;
                save_here = true;
            }
            const bool is_last = (pf_done + chunk == n_prefill);
            lg = st.eng.eval(prompt_tokens.data() + reused + pf_done, (int) chunk, is_last);
            if (is_last && !lg) break;
            pf_done += chunk;
            if (save_here) {
                st.eng.save_state(st.sys_kv);
                st.sys_tokens.assign(prompt_tokens.begin(), prompt_tokens.begin() + (ptrdiff_t) sys_save_split);
                sys_kv_saved = sys_save_split;
                sys_save_split = 0;
            }
        }
        const double t_pf = wall_now() - t_pf0;
        if (!lg) {
            if (!kv_guard.active) {
                st.eng.reset();
                st.cached_tokens.clear();
            }
            send_error_json(client_fd, 500, "Internal Server Error", "engine eval returned null logits", "server_error");
            return;
        }
        st.cached_tokens.insert(st.cached_tokens.end(), prompt_tokens.begin() + (ptrdiff_t) reused, prompt_tokens.end());

        // Start SSE response headers + initial role delta chunk
        bool client_alive = true;
        auto send_sse_chunk = [&](const std::string & delta_json, const char * finish_reason) -> bool {
            if (!client_alive) return false;
            std::string chunk = "data: {\"id\":\"" + req_id +
                                "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                                ",\"model\":\"" + json_escape(resp_model) +
                                "\",\"choices\":[{\"index\":0,\"delta\":" + delta_json +
                                ",\"finish_reason\":" + (finish_reason ? ("\"" + std::string(finish_reason) + "\"") : "null") +
                                "}]}\n\n";
            if (!send_str(client_fd, chunk)) {
                client_alive = false;
                return false;
            }
            return true;
        };

        if (req.stream) {
            if (!send_sse_headers(client_fd)) return;
            if (!send_sse_chunk("{\"role\":\"assistant\"}", nullptr)) return;
        }

        std::mt19937_64 rng;
        if (req.sample.seed >= 0) {
            rng.seed((uint64_t) req.sample.seed);
        } else {
            std::random_device rd;
            rng.seed(((uint64_t) rd() << 32) ^ (uint64_t) rd() ^ (uint64_t) created ^ seq);
        }

        const int nv  = st.eng.n_vocab();
        const int nvp = st.eng.n_vocab_pad();
        const int max_new = std::min(req.max_tokens, st.cfg.max_ctx - (int) prompt_tokens.size());

        std::string pending_utf8;
        std::string hold_buf;
        std::string full_content;
        std::string raw_tail_check; // checks stop strings in session mode
        std::string finish_reason = "length";
        int completion_tokens = 0;

        // Streaming state for common_chat_session (reasoning_content + content + tool_calls)
        common_chat_msg chat_msg = use_chat_session ? chat_session.msg() : common_chat_msg{};
        std::vector<std::string> generated_tc_ids;
        std::set<size_t> sent_tc_names;
        uint64_t tc_seq = 0;
        auto gen_tc_id = [&]() -> std::string {
            return "call_" + std::to_string(created) + "_" + std::to_string(seq) + "_" + std::to_string(++tc_seq);
        };

        auto emit_chat_diffs = [&](const std::vector<common_chat_msg_diff> & all_diffs, bool is_partial) -> bool {
            if (!req.stream) return true;
            for (const auto & d_in : all_diffs) {
                auto d = d_in;
                // Flush pending tool-call headers before emitting new delta types
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (sent_tc_names.count(i) || chat_msg.tool_calls[i].name.empty()) continue;
                    if (d.tool_call_index != i || !d.tool_call_delta.arguments.empty()) {
                        common_chat_tool_call hdr;
                        hdr.id = chat_msg.tool_calls[i].id;
                        hdr.name = chat_msg.tool_calls[i].name;
                        if (!send_sse_chunk(build_tool_call_delta_json(i, hdr, true), nullptr)) return false;
                        sent_tc_names.insert(i);
                    }
                }
                if (d.tool_call_index == std::string::npos) {
                    if (!d.reasoning_content_delta.empty()) {
                        if (!send_sse_chunk("{\"reasoning_content\":\"" + json_escape(d.reasoning_content_delta) + "\"}", nullptr)) {
                            return false;
                        }
                    }
                    if (!d.content_delta.empty()) {
                        if (!send_sse_chunk("{\"content\":\"" + json_escape(d.content_delta) + "\"}", nullptr)) {
                            return false;
                        }
                    }
                } else {
                    size_t i = d.tool_call_index;
                    if (sent_tc_names.count(i)) {
                        if (!d.tool_call_delta.arguments.empty()) {
                            if (!send_sse_chunk(build_tool_call_delta_json(i, d.tool_call_delta, false), nullptr)) return false;
                        }
                    } else if (!d.tool_call_delta.arguments.empty() || !is_partial) {
                        d.tool_call_delta.id   = chat_msg.tool_calls[i].id;
                        d.tool_call_delta.name = chat_msg.tool_calls[i].name;
                        if (!send_sse_chunk(build_tool_call_delta_json(i, d.tool_call_delta, true), nullptr)) return false;
                        sent_tc_names.insert(i);
                    }
                }
            }
            if (!is_partial) {
                for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                    if (!sent_tc_names.count(i) && !chat_msg.tool_calls[i].name.empty()) {
                        if (!send_sse_chunk(build_tool_call_delta_json(i, chat_msg.tool_calls[i], true), nullptr)) return false;
                        sent_tc_names.insert(i);
                    }
                }
            }
            return true;
        };

        auto feed_chat_session = [&](const common_chat_input & chunk, bool is_partial) -> bool {
            try {
                auto prev = chat_msg;
                auto next = is_partial ? chat_session.feed(chunk) : chat_session.finish(chunk);
                if (!next.empty()) {
                    next.set_tool_call_ids(generated_tc_ids, gen_tc_id);
                    // Guard against PEG backtracking mid-stream (which would make compute_diffs throw)
                    if (next.tool_calls.size() < prev.tool_calls.size() ||
                        next.content.size() < prev.content.size() ||
                        next.reasoning_content.size() < prev.reasoning_content.size()) {
                        return true;
                    }
                    auto diffs = common_chat_msg_diff::compute_diffs(prev, next);
                    chat_msg = next;
                    return emit_chat_diffs(diffs, is_partial);
                }
            } catch (const std::exception & e) {
                fprintf(stderr, "[ink-server] chat_session diff warning (non-fatal): %s\n", e.what());
            } catch (...) {
                fprintf(stderr, "[ink-server] chat_session unknown warning (non-fatal)\n");
            }
            return true;
        };

        auto emit_text = [&](const std::string & piece) -> bool {
            if (piece.empty()) return true;
            if (req.stream) {
                return send_sse_chunk("{\"content\":\"" + json_escape(piece) + "\"}", nullptr);
            } else {
                full_content += piece;
                return true;
            }
        };

        // Process newly completed UTF-8 text through stop-string holdback buffer (fallback mode).
        auto push_utf8_text = [&](const std::string & chunk_utf8) -> bool {
            if (chunk_utf8.empty()) return true;
            if (req.stop.empty()) {
                return emit_text(chunk_utf8);
            }
            hold_buf += chunk_utf8;
            size_t best_pos = std::string::npos;
            for (const auto & sw : req.stop) {
                size_t p = hold_buf.find(sw);
                if (p != std::string::npos && p < best_pos) best_pos = p;
            }
            if (best_pos != std::string::npos) {
                if (best_pos > 0) emit_text(hold_buf.substr(0, best_pos));
                hold_buf.clear();
                finish_reason = "stop";
                return false;
            }
            size_t keep = 0;
            for (const auto & sw : req.stop) {
                const size_t max_k = std::min(hold_buf.size(), sw.size() > 0 ? sw.size() - 1 : 0);
                for (size_t k = max_k; k > keep; --k) {
                    if (hold_buf.compare(hold_buf.size() - k, k, sw, 0, k) == 0) {
                        keep = k;
                        break;
                    }
                }
            }
            if (hold_buf.size() > keep) {
                size_t safe = hold_buf.size() - keep;
                while (safe > 0 && ((unsigned char) hold_buf[safe] & 0xC0u) == 0x80u) --safe;
                if (safe > 0) {
                    if (!emit_text(hold_buf.substr(0, safe))) return false;
                    hold_buf.erase(0, safe);
                }
            }
            return true;
        };

        std::vector<int32_t> gen_toks;
        gen_toks.reserve((size_t) std::min(max_new, 4096));
        std::string raw_gen_tail;
        std::string raw_gen_full;
        bool forced_text_mode = prefilled_nothink;
        const char * forced_text_reason = nullptr;
        int effort_think_cap = 4608;
        if (req.reasoning_effort.find("minimal") != std::string::npos || req.reasoning_effort == "0.10" || req.reasoning_effort == "0.1") {
            effort_think_cap = 1536;
        } else if (req.reasoning_effort.find("low") != std::string::npos || req.reasoning_effort == "0.20" || req.reasoning_effort == "0.2") {
            effort_think_cap = 3072;
        } else if (req.reasoning_effort.find("high") != std::string::npos || req.reasoning_effort.find("max") != std::string::npos ||
                   req.reasoning_effort == "0.9" || req.reasoning_effort == "0.90" || req.reasoning_effort == "0.99") {
            effort_think_cap = 6144;
        }
        const int reserve_cap = (max_new >= 1024) ? (max_new - std::min(1536, max_new / 4)) : (max_new * 3 / 4);
        const int think_cap = std::max(128, std::min(effort_think_cap, reserve_cap));

        auto detect_repeat_loop = [](const std::vector<int32_t> & toks, int min_reps_multi) -> bool {
            const size_t n = toks.size();
            for (int p = 1; p <= 16; ++p) {
                const int reps = (p == 1) ? std::max(10, min_reps_multi * 2) : min_reps_multi;
                const size_t need = (size_t) p * (size_t) reps;
                if (n < need) continue;
                bool match = true;
                for (size_t i = 0; i < need - (size_t) p; ++i) {
                    if (toks[n - need + i] != toks[n - need + i + (size_t) p]) {
                        match = false;
                        break;
                    }
                }
                if (match) return true;
            }
            // Catch long-period / alternating paragraph loops (e.g. 40-300 tok blocks repeating 3+ times)
            constexpr size_t W = 20;
            if (n >= W * 3) {
                const size_t win_start = (n > 1024) ? (n - 1024) : 0;
                int hits = 0;
                for (size_t pos = win_start; pos + W <= n - W; ) {
                    if (toks[pos] == toks[n - W] &&
                        memcmp(toks.data() + pos, toks.data() + (n - W), W * sizeof(int32_t)) == 0) {
                        if (++hits >= 2) return true; // 3 total occurrences (2 prior + current tail)
                        pos += W;
                    } else {
                        ++pos;
                    }
                }
            }
            return false;
        };

        auto emit_forced_text_chunk = [&](const std::string & chunk) -> bool {
            if (chunk.empty()) return true;
            chat_msg.content += chunk;
            if (req.stream) {
                return send_sse_chunk("{\"content\":\"" + json_escape(chunk) + "\"}", nullptr);
            }
            return true;
        };

        // Emit one generated token. Returns true to continue generating, false to stop.
        auto accept_generated_token = [&](int32_t tok) -> bool {
            if (llama_vocab_is_eog(st.vocab, (llama_token) tok)) {
                finish_reason = "stop";
                return false;
            }
            ++completion_tokens;
            gen_toks.push_back(tok);
            if (forced_text_mode) {
                std::string piece_sp = st.token_to_piece(tok, true);
                if (piece_sp == "<|end_message|>" ||
                    piece_sp == "<|content_model_end_sampling|>" ||
                    piece_sp == "<|message_model|>") {
                    finish_reason = "stop";
                    return false;
                }
                std::string piece = st.token_to_piece(tok, false);
                if (!piece.empty()) {
                    pending_utf8 += piece;
                    size_t ready = utf8_complete_prefix_len(pending_utf8);
                    if (ready > 0) {
                        std::string out_chunk = utf8_sanitize(pending_utf8.substr(0, ready));
                        pending_utf8.erase(0, ready);
                        if (!emit_forced_text_chunk(out_chunk)) return false;
                    }
                }
            } else if (use_chat_session) {
                std::string piece_sp = st.token_to_piece(tok, true);
                if (piece_sp == "<|content_model_end_sampling|>") {
                    finish_reason = "stop";
                    return false;
                }
                if (!piece_sp.empty()) {
                    if (raw_gen_full.size() < 65536) raw_gen_full += piece_sp;
                    raw_gen_tail += piece_sp;
                    if (raw_gen_tail.size() > 256) {
                        raw_gen_tail.erase(0, raw_gen_tail.size() - 128);
                    }
                    common_chat_input ci;
                    ci.append(piece_sp, (llama_token) tok);
                    if (!feed_chat_session(ci, true)) return false;
                    if (!req.stop.empty()) {
                        raw_tail_check += piece_sp;
                        for (const auto & sw : req.stop) {
                            if (raw_tail_check.find(sw) != std::string::npos) {
                                finish_reason = "stop";
                                return false;
                            }
                        }
                        if (raw_tail_check.size() > 256) {
                            raw_tail_check.erase(0, raw_tail_check.size() - 128);
                        }
                    }
                }
            } else {
                std::string piece = st.token_to_piece(tok, false);
                if (!piece.empty()) {
                    pending_utf8 += piece;
                    size_t ready = utf8_complete_prefix_len(pending_utf8);
                    if (ready > 0) {
                        std::string out_chunk = utf8_sanitize(pending_utf8.substr(0, ready));
                        pending_utf8.erase(0, ready);
                        if (!push_utf8_text(out_chunk)) return false;
                    }
                }
            }
            if (!client_alive) return false;
            if (completion_tokens >= max_new) {
                finish_reason = "length";
                return false;
            }
            return true;
        };

        // History + bigram index for 0-ms lossless suffix speculative decoding (default ON) + optional DSpark
        const bool is_qwen4        = (st.eng.arch_name() == "qwen4exp");
        const bool use_dspark      = false;
        const bool dspark_only     = false;
        const bool use_suffix_spec = !is_qwen4 && !dspark_only && (!getenv("SMOL_SUFFIX_SPEC") || atoi(getenv("SMOL_SUFFIX_SPEC")) != 0);
        const int  max_draft       = getenv("INK_DRAFT_K") ? std::min(7, std::max(1, atoi(getenv("INK_DRAFT_K")))) : 4;

        std::vector<int32_t> hist = prompt_tokens;
        auto bg_key = [](int32_t a, int32_t b) -> uint64_t {
            return ((uint64_t)(uint32_t) a << 32) | (uint32_t) b;
        };
        std::unordered_map<uint64_t, std::vector<int>> bg_idx;
        if (use_suffix_spec) {
            bg_idx.reserve(hist.size() * 2 + 256);
            for (int i = 1; i < (int) hist.size(); ++i) {
                bg_idx[bg_key(hist[i - 1], hist[i])].push_back(i);
            }
        }
        auto push_hist = [&](int32_t tok) {
            if (use_suffix_spec && !hist.empty()) {
                bg_idx[bg_key(hist.back(), tok)].push_back((int) hist.size());
            }
            hist.push_back(tok);
        };

        const double t_dec0 = wall_now();

        // Sample first token from prefill logits (for prefilled_nothink, restrict token 0 to non-specials
        // so the model cannot immediately emit <|end_message|> and jump back into thinking)
        const int nv_first = prefilled_nothink ? std::min(nv, 199999) : nv;
        TargetDist dist0 = build_target_dist(lg, nv_first, req.sample, hist);
        int32_t cur = sample_from_dist(dist0, rng);
        bool keep_going = accept_generated_token(cur);
        if (keep_going) {
            push_hist(cur);
        }

        bool chat_session_finished = false;

        // Force-close thinking if the model loops, hits the thinking budget reserve, or stops right after
        // thinking with zero output/tool_calls. When tools are present, keep chat_session active and transition
        // to <|end_message|><|message_model|> (blocking <|content_thinking|>) so the model can still emit tool_calls!
        bool think_budget_recovered = false;
        auto force_transition_to_text = [&](bool include_cur, const char * reason) -> bool {
            if (!use_chat_session || forced_text_mode || think_budget_recovered || !client_alive) return false;
            if (!chat_msg.content.empty() || !chat_msg.tool_calls.empty()) return false;
            if (completion_tokens >= max_new - 8) return false;

            const std::string end_tag = is_qwen4 ? "</think>" : "<|end_message|>";
            const bool already_ended =
                raw_gen_tail.size() >= end_tag.size() &&
                raw_gen_tail.compare(raw_gen_tail.size() - end_tag.size(), end_tag.size(), end_tag) == 0;
            const bool allow_tools = !req.oai_tools.empty() && std::string(reason) != "eog_after_think";
            const std::string bridge_str = is_qwen4
                ? (already_ended ? "\n\n" : "\n</think>\n\n")
                : (allow_tools
                    ? (already_ended ? "<|message_model|>" : "<|end_message|><|message_model|>")
                    : (already_ended ? "<|message_model|><|content_text|>" : "<|end_message|><|message_model|><|content_text|>"));
            const std::vector<int32_t> bridge_toks = st.tokenize_prompt(bridge_str);
            if (bridge_toks.empty()) return false;

            std::vector<int32_t> inject;
            if (include_cur) inject.push_back(cur);
            inject.insert(inject.end(), bridge_toks.begin(), bridge_toks.end());
            if (st.eng.pos() + (int) inject.size() >= st.cfg.max_ctx) return false;

            const float * lg2 = st.eng.eval(inject.data(), (int) inject.size(), true);
            if (!lg2) return false;
            st.cached_tokens.insert(st.cached_tokens.end(), inject.begin(), inject.end());
            for (int32_t bt : bridge_toks) push_hist(bt);

            think_budget_recovered = true;
            forced_text_reason = reason;
            gen_toks.clear();
            pending_utf8.clear();
            finish_reason = "length";

            if (allow_tools) {
                // Feed the bridge tokens into the live chat_session so tool_calls & content parse natively
                for (int32_t bt : bridge_toks) {
                    std::string psp = st.token_to_piece(bt, true);
                    if (!psp.empty()) {
                        if (raw_gen_full.size() < 65536) raw_gen_full += psp;
                        raw_gen_tail += psp;
                        common_chat_input ci;
                        ci.append(psp, (llama_token) bt);
                        if (!feed_chat_session(ci, true)) return false;
                    }
                }
                // Mask <|content_thinking|> (200008) and EOG on the next token so it emits a tool call or <|content_text|>
                std::vector<float> masked_lg(lg2, lg2 + nv);
                const std::vector<int32_t> th_toks = st.tokenize_prompt("<|content_thinking|>");
                for (int32_t tt : th_toks) if (tt >= 0 && tt < nv) masked_lg[tt] = -1e30f;
                for (int32_t t = 0; t < nv; ++t) {
                    if (llama_vocab_is_eog(st.vocab, (llama_token) t)) masked_lg[t] = -1e30f;
                }
                TargetDist dist_ans = build_target_dist(masked_lg.data(), nv, req.sample, hist);
                int32_t first_ans = sample_from_dist(dist_ans, rng);
                keep_going = accept_generated_token(first_ans);
                if (keep_going) {
                    cur = first_ans;
                    push_hist(cur);
                }
                return true;
            }

            // No tools registered (or EOG-after-think): finalize thinking and switch to direct text mode
            if (!chat_session_finished) {
                feed_chat_session(common_chat_input{}, false);
                chat_session_finished = true;
            }
            forced_text_mode = true;

            TargetDist dist_ans = build_target_dist(lg2, std::min(nv, 199999), req.sample, hist);
            int32_t first_ans = sample_from_dist(dist_ans, rng);
            keep_going = accept_generated_token(first_ans);
            if (keep_going) {
                cur = first_ans;
                push_hist(cur);
            }
            return true;
        };

        auto try_extract_fallback_tool_calls = [&]() -> bool {
            if (!chat_msg.tool_calls.empty() || req.oai_tools.empty()) return false;
            const std::string marker = "<|content_invoke_tool_json|>";
            const std::string end_mk = "<|end_message|>";
            const std::string hdr_mk = "<|message_model|>";
            size_t pos = 0;
            bool found = false;
            while ((pos = raw_gen_full.find(marker, pos)) != std::string::npos) {
                std::string prefix_name;
                size_t hdr = raw_gen_full.rfind(hdr_mk, pos);
                if (hdr != std::string::npos) {
                    prefix_name = trim_ascii(raw_gen_full.substr(hdr + hdr_mk.size(), pos - (hdr + hdr_mk.size())));
                }
                size_t body_start = pos + marker.size();
                size_t body_end = raw_gen_full.find(end_mk, body_start);
                std::string json_str = trim_ascii(raw_gen_full.substr(body_start,
                    body_end == std::string::npos ? std::string::npos : (body_end - body_start)));
                pos = (body_end == std::string::npos) ? raw_gen_full.size() : (body_end + end_mk.size());
                if (json_str.empty()) continue;
                try {
                    common_json cj = common_json::parse(json_str);
                    if (!cj.is_object()) continue;
                    std::string tname = prefix_name;
                    if (cj.contains("name") && cj.at("name").is_string() && !cj.at("name").get<std::string>().empty()) {
                        tname = cj.at("name").get<std::string>();
                    }
                    std::string targs;
                    if (cj.contains("args")) {
                        targs = cj.at("args").is_string() ? cj.at("args").get<std::string>() : cj.at("args").dump();
                    } else if (cj.contains("arguments")) {
                        targs = cj.at("arguments").is_string() ? cj.at("arguments").get<std::string>() : cj.at("arguments").dump();
                    } else {
                        targs = cj.dump();
                    }
                    if (tname.empty() && req.oai_tools.size() == 1) {
                        tname = req.oai_tools[0].name;
                    }
                    if (!tname.empty()) {
                        common_chat_tool_call tc;
                        tc.id = gen_tc_id();
                        tc.name = tname;
                        tc.arguments = targs;
                        size_t idx = chat_msg.tool_calls.size();
                        chat_msg.tool_calls.push_back(tc);
                        if (req.stream && client_alive) {
                            send_sse_chunk(build_tool_call_delta_json(idx, tc, true), nullptr);
                            sent_tc_names.insert(idx);
                        }
                        found = true;
                    }
                } catch (...) {
                    // ignore unparseable tool JSON
                }
            }
            if (found) finish_reason = "tool_calls";
            return found;
        };

        auto maybe_recover_eog_after_think = [&]() {
            if (keep_going || !client_alive || !use_chat_session || forced_text_mode || finish_reason != "stop") return;
            if (!chat_session_finished) {
                feed_chat_session(common_chat_input{}, false);
                chat_session_finished = true;
            }
            if (try_extract_fallback_tool_calls()) {
                return;
            }
            if (!chat_msg.reasoning_content.empty() && chat_msg.content.empty() && chat_msg.tool_calls.empty()) {
                std::string tail_dbg = raw_gen_full.size() > 240 ? raw_gen_full.substr(raw_gen_full.size() - 240) : raw_gen_full;
                fprintf(stderr, "[ink-server] eog_after_think raw_tail=%s\n", json_escape(tail_dbg).c_str());
                force_transition_to_text(false, "eog_after_think");
            }
        };

        while (keep_going && client_alive) {
            const int kv_rem   = st.cfg.max_ctx - st.eng.pos();
            const int rem_toks = max_new - completion_tokens;
            if (kv_rem < 1 || rem_toks < 1) {
                finish_reason = "length";
                break;
            }

            std::vector<int32_t> draft;
            const int k_want = std::min({max_draft, 7, kv_rem - 1, rem_toks - 1});
            if ((use_suffix_spec || use_dspark) && k_want >= 1) {
                // 1. Check strong 0-ms suffix match (L >= 4, 100% lossless via exact verify_draft_token)
                const int H = (int) hist.size();
                if (use_suffix_spec && H >= 5) {
                    auto it = bg_idx.find(bg_key(hist[H - 2], hist[H - 1]));
                    if (it != bg_idx.end()) {
                        const auto & occ = it->second;
                        int best_end = -1, best_L = 0;
                        for (int idx = (int) occ.size() - 1; idx >= 0; --idx) {
                            const int e = occ[idx];
                            if (e >= H - 1) continue;
                            int L = 2;
                            while (L < 16 && e - L >= 0 && H - 1 - L >= 0 && hist[e - L] == hist[H - 1 - L]) ++L;
                            if (L > best_L) { best_L = L; best_end = e; if (L == 16) break; }
                        }
                        if (best_L >= 4 && best_end >= 0 && best_end + 1 < H) {
                            const int avail = std::min(k_want, H - (best_end + 1));
                            for (int k = 0; k < avail; ++k) draft.push_back(hist[best_end + 1 + k]);
                        }
                    }
                }
                // 2. DSpark draft hook (reserved)
                (void) use_dspark;
            }

            if (draft.empty()) {
                // Fast single-token eval(1) decode
                const float * row = st.eng.step(cur, true);
                st.cached_tokens.push_back(cur);
                TargetDist dist = build_target_dist(row, nv, req.sample, hist);
                int32_t next_tok = sample_from_dist(dist, rng);
                keep_going = accept_generated_token(next_tok);
                if (keep_going) {
                    cur = next_tok;
                    push_hist(cur);
                } else {
                    maybe_recover_eog_after_think();
                }
            } else {
                int32_t batch[8];
                batch[0] = cur;
                const int d = (int) draft.size();
                for (int k = 0; k < d; ++k) batch[k + 1] = draft[k];
                const int T = 1 + d;

                const float * lgs = st.eng.eval_verify(batch, T);
                int acc = 0;
                int32_t bonus_tok = -1;
                bool stop_now = false;

                for (int t = 0; t < d; ++t) {
                    TargetDist dist = build_target_dist(lgs + (size_t) t * nvp, nv, req.sample, hist);
                    auto [ok, tok] = verify_draft_token(dist, draft[t], rng);
                    if (ok) {
                        if (!accept_generated_token(draft[t])) {
                            stop_now = true;
                            break;
                        }
                        push_hist(draft[t]);
                        ++acc;
                    } else {
                        bonus_tok = tok;
                        break;
                    }
                }
                if (!stop_now && acc == d) {
                    TargetDist dist = build_target_dist(lgs + (size_t) d * nvp, nv, req.sample, hist);
                    bonus_tok = sample_from_dist(dist, rng);
                }

                // Keep batch[0..acc] in KV/conv cache and DSpark cache; keep cached_tokens exact
                st.eng.rollback(acc + 1);
                for (int i = 0; i <= acc; ++i) st.cached_tokens.push_back(batch[i]);

                if (stop_now) {
                    keep_going = false;
                } else {
                    keep_going = accept_generated_token(bonus_tok);
                    if (keep_going) {
                        cur = bonus_tok;
                        push_hist(cur);
                    }
                }
                maybe_recover_eog_after_think();
            }

            // Anti-loop & thinking-budget guards
            if (keep_going && client_alive) {
                const bool still_thinking = use_chat_session && !forced_text_mode &&
                                            chat_msg.content.empty() && chat_msg.tool_calls.empty();
                if (still_thinking) {
                    if (detect_repeat_loop(gen_toks, 4)) {
                        force_transition_to_text(true, "think_loop");
                    } else if (completion_tokens >= think_cap) {
                        force_transition_to_text(true, "think_budget");
                    }
                } else if (detect_repeat_loop(gen_toks, 4)) {
                    finish_reason = "stop";
                    keep_going = false;
                }
            }
        }

        // Flush any remaining buffered UTF-8 / stop holdback / chat_session final parse
        if (client_alive) {
            if (forced_text_mode) {
                if (!pending_utf8.empty()) {
                    emit_forced_text_chunk(utf8_sanitize(pending_utf8));
                    pending_utf8.clear();
                }
            } else if (use_chat_session) {
                if (!chat_session_finished) {
                    feed_chat_session(common_chat_input{}, false);
                    chat_session_finished = true;
                }
                if (!chat_msg.tool_calls.empty()) {
                    finish_reason = "tool_calls";
                }
            } else {
                if (!pending_utf8.empty()) {
                    push_utf8_text(utf8_sanitize(pending_utf8));
                    pending_utf8.clear();
                }
                if (!hold_buf.empty() && client_alive) {
                    emit_text(hold_buf);
                    hold_buf.clear();
                }
            }
        }

        const double t_dec = std::max(1e-6, wall_now() - t_dec0);

        if (req.stream) {
            if (client_alive) {
                send_sse_chunk("{}", finish_reason.c_str());
                if (req.include_usage && client_alive) {
                    std::string uchunk = "data: {\"id\":\"" + req_id +
                        "\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"" + json_escape(resp_model) +
                        "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens.size()) +
                        ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                        ",\"total_tokens\":" + std::to_string(prompt_tokens.size() + (size_t) completion_tokens) +
                        "}}\n\n";
                    send_str(client_fd, uchunk);
                }
                if (client_alive) {
                    send_str(client_fd, "data: [DONE]\n\n");
                }
            }
        } else {
            std::string msg_json = "{\"role\":\"assistant\"";
            if (use_chat_session) {
                if (!chat_msg.reasoning_content.empty()) {
                    msg_json += ",\"reasoning_content\":\"" + json_escape(chat_msg.reasoning_content) + "\"";
                }
                if (chat_msg.content.empty() && !chat_msg.tool_calls.empty()) {
                    msg_json += ",\"content\":null";
                } else {
                    msg_json += ",\"content\":\"" + json_escape(chat_msg.content) + "\"";
                }
                if (!chat_msg.tool_calls.empty()) {
                    msg_json += ",\"tool_calls\":[";
                    for (size_t i = 0; i < chat_msg.tool_calls.size(); ++i) {
                        if (i > 0) msg_json += ",";
                        const auto & tc = chat_msg.tool_calls[i];
                        msg_json += "{\"id\":\"" + json_escape(tc.id) +
                                    "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(tc.name) +
                                    "\",\"arguments\":\"" + json_escape(tc.arguments) + "\"}}";
                    }
                    msg_json += "]";
                }
            } else {
                msg_json += ",\"content\":\"" + json_escape(full_content) + "\"";
            }
            msg_json += "}";

            std::string body =
                "{\"id\":\"" + req_id +
                "\",\"object\":\"chat.completion\",\"created\":" + std::to_string(created) +
                ",\"model\":\"" + json_escape(resp_model) +
                "\",\"choices\":[{\"index\":0,\"message\":" + msg_json +
                ",\"finish_reason\":\"" + finish_reason +
                "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(prompt_tokens.size()) +
                ",\"completion_tokens\":" + std::to_string(completion_tokens) +
                ",\"total_tokens\":" + std::to_string(prompt_tokens.size() + (size_t) completion_tokens) +
                "}}";
            send_json_response(client_fd, 200, "OK", body);
        }

        fprintf(stderr,
            "[ink-server] POST %s model=%s effort=%s max_tok=%d rp=%.2f stream=%d tools=%zu prompt=%zu (cached=%zu, prefill=%zu in %.2fs = %.1f tok/s) "
            "gen=%d in %.2fs = %.2f tok/s think=%zu text=%zu tc=%zu finish=%s%s%s%s%s\n",
            http_req.path.c_str(), resp_model.c_str(), req.reasoning_effort.c_str(), req.max_tokens, req.sample.repeat_penalty,
            req.stream ? 1 : 0, req.oai_tools.size(),
            prompt_tokens.size(), reused, n_prefill, t_pf, n_prefill / std::max(1e-6, t_pf),
            completion_tokens, t_dec, completion_tokens / t_dec,
            use_chat_session ? chat_msg.reasoning_content.size() : (size_t) 0,
            use_chat_session ? chat_msg.content.size() : full_content.size(),
            use_chat_session ? chat_msg.tool_calls.size() : (size_t) 0,
            finish_reason.c_str(),
            forced_text_reason ? (std::string(" [recovered:") + forced_text_reason + "]").c_str() : "",
            kv_guard.active ? (std::string(" [kv_preserved:") + std::to_string(kv_guard.saved_tokens.size()) + "]").c_str() : "",
            sys_kv_hit ? " [sys_kv_hit]" : (sys_kv_saved ? (std::string(" [sys_kv_saved:") + std::to_string(sys_kv_saved) + "]").c_str() : ""),
            client_alive ? "" : " (disconnected)");
    }
}

static void handle_client(int client_fd, ServerState * st) {
    // Low-latency SSE flushing
    int one = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv;
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    HttpRequest req;
    if (!read_http_request(client_fd, req)) {
        close(client_fd);
        return;
    }

    if (req.method == "OPTIONS") {
        std::string resp =
            "HTTP/1.1 204 No Content\r\n"
            + std::string(CORS_HEADERS) +
            "Access-Control-Max-Age: 86400\r\n"
            "Content-Length: 0\r\n"
            "Connection: close\r\n"
            "\r\n";
        send_str(client_fd, resp);
        close(client_fd);
        return;
    }

    if (req.method == "GET" && (req.path == "/health" || req.path == "/")) {
        send_json_response(client_fd, 200, "OK", "{\"status\":\"ok\"}");
        close(client_fd);
        return;
    }

    const std::vector<std::string> aliases = {
        st->cfg.alias,
        st->cfg.alias + "-high",
        st->cfg.alias + "-nothink"
    };

    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
        std::string body = "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < aliases.size(); ++i) {
            if (i > 0) body += ",";
            body += "{\"id\":\"" + json_escape(aliases[i]) +
                    "\",\"object\":\"model\",\"created\":" + std::to_string(st->created_ts) +
                    ",\"owned_by\":\"inkling-metal\"}";
        }
        body += "]}";
        send_json_response(client_fd, 200, "OK", body);
        close(client_fd);
        return;
    }

    if (req.method == "GET") {
        for (const auto & id : aliases) {
            if (req.path == "/v1/models/" + id) {
                std::string body =
                    "{\"id\":\"" + json_escape(id) +
                    "\",\"object\":\"model\",\"created\":" + std::to_string(st->created_ts) +
                    ",\"owned_by\":\"inkling-metal\"}";
                send_json_response(client_fd, 200, "OK", body);
                close(client_fd);
                return;
            }
        }
    }

    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
        try {
            handle_chat_completions(client_fd, *st, req);
        } catch (const std::exception & e) {
            fprintf(stderr, "[ink-server] unhandled request exception (isolated): %s\n", e.what());
        } catch (...) {
            fprintf(stderr, "[ink-server] unhandled unknown request exception (isolated)\n");
        }
        close(client_fd);
        return;
    }

    send_error_json(client_fd, 404, "Not Found", "unknown endpoint: " + req.method + " " + req.path, "not_found_error");
    close(client_fd);
}

static void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s -m MODEL.gguf [options]\n"
        "Options:\n"
        "  --host ADDR           Bind address (default: 0.0.0.0)\n"
        "  --port, -p PORT       TCP port (default: 8080)\n"
        "  -m, --model PATH      GGUF (or .inkpack) model path (or $INK_MODEL)\n"
        "  --tokenizer PATH      GGUF path for vocab/chat-template (default: same as -m)\n"
        "  --alias, -a NAME      Model ID advertised in /v1/models (default: inkling-2-mini)\n"
        "  --max-ctx, -c N       Context size (default: $INK_CTX or 4096)\n"
        "  --ubatch, -ub N       Prefill ubatch size (default: $INK_UB or 256)\n"
        "  --cache-mib N         Expert cache budget in MiB (default: $INK_CACHE_MIB or 2048)\n"
        "  --io-threads N        SSD I/O threads (default: $INK_IO_THREADS or 12)\n"
        "  --shader-dir DIR      Metal shader directory (default: %s)\n"
        "  --chat-template STR   Optional chat template override\n"
        "  --quiet               Disable verbose engine logging\n"
        "  -h, --help            Show this help\n",
        prog, SMOL_SHADER_DIR);
}

} // namespace

int main(int argc, char ** argv) {
    ServerState st;
    st.created_ts = (int64_t) std::time(nullptr);

    // Seed defaults from INK_* environment variables (CLI flags override)
    if (const char * v = getenv("INK_MODEL"))      st.cfg.model_path = v;
    if (const char * v = getenv("INK_CTX"))        st.cfg.max_ctx    = std::max(256, atoi(v));
    if (const char * v = getenv("INK_UB"))         st.cfg.ubatch     = std::max(1, atoi(v));
    if (const char * v = getenv("INK_CACHE_MIB"))  st.cfg.cache_mib  = (size_t) std::max(64, atoi(v));
    if (const char * v = getenv("INK_IO_THREADS")) st.cfg.io_threads = std::max(1, atoi(v));
    if (const char * v = getenv("INK_SHADER_DIR")) st.cfg.shader_dir = v;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_val = [&](const char * flag) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "ink-server: missing value for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (arg == "--host") {
            st.cfg.host = need_val("--host");
        } else if (arg == "--port" || arg == "-p") {
            st.cfg.port = atoi(need_val("--port"));
        } else if (arg == "-m" || arg == "--model") {
            st.cfg.model_path = need_val("-m");
        } else if (arg == "--tokenizer") {
            st.cfg.tok_path = need_val("--tokenizer");
        } else if (arg == "--alias" || arg == "-a") {
            st.cfg.alias = need_val("--alias");
        } else if (arg == "--max-ctx" || arg == "-c") {
            st.cfg.max_ctx = std::max(256, atoi(need_val("--max-ctx")));
        } else if (arg == "--ubatch" || arg == "-ub") {
            st.cfg.ubatch = std::max(1, atoi(need_val("--ubatch")));
        } else if (arg == "--cache-mib") {
            st.cfg.cache_mib = (size_t) std::max(64, atoi(need_val("--cache-mib")));
        } else if (arg == "--io-threads") {
            st.cfg.io_threads = std::max(1, atoi(need_val("--io-threads")));
        } else if (arg == "--shader-dir") {
            st.cfg.shader_dir = need_val("--shader-dir");
        } else if (arg == "--chat-template") {
            st.cfg.chat_template = need_val("--chat-template");
        } else if (arg == "--quiet") {
            st.cfg.verbose = false;
        } else if (arg == "--verbose" || arg == "-v") {
            st.cfg.verbose = true;
        } else {
            fprintf(stderr, "ink-server: unknown argument: %s\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (st.cfg.model_path.empty()) {
        fprintf(stderr, "ink-server: error: -m MODEL.gguf is required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (st.cfg.tok_path.empty()) st.cfg.tok_path = st.cfg.model_path;

    // 1. Load vocab & chat template via libllama (vocab_only = true, zero weight RAM)
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    st.lmodel = llama_model_load_from_file(st.cfg.tok_path.c_str(), mp);
    if (!st.lmodel) {
        // Fallback for Qwen4 GGUFs whose pre-tokenizer type 'qwen4' isn't yet in an older libllama build
        llama_model_kv_override ov[2] = {};
        ov[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        strcpy(ov[0].key, "tokenizer.ggml.pre");
        strcpy(ov[0].val_str, "qwen2");
        mp.kv_overrides = ov;
        st.lmodel = llama_model_load_from_file(st.cfg.tok_path.c_str(), mp);
    }
    if (!st.lmodel) {
        fprintf(stderr, "smol-server: failed to load vocab/template from %s\n", st.cfg.tok_path.c_str());
        llama_backend_free();
        return 1;
    }
    st.vocab = llama_model_get_vocab(st.lmodel);
    st.raw_chat_tmpl = llama_model_chat_template(st.lmodel, nullptr);
    try {
        st.chat_tmpls = common_chat_templates_init(st.lmodel, st.cfg.chat_template);
    } catch (const std::exception & e) {
        fprintf(stderr, "[smol-server] common_chat_templates_init warning: %s (will use llama_chat_apply_template)\n", e.what());
    } catch (...) {
        fprintf(stderr, "[smol-server] common_chat_templates_init unknown exception\n");
    }

    // 2. Initialize smol-metal Engine
    smol::Options opt;
    opt.model      = st.cfg.model_path;
    opt.shader_dir = st.cfg.shader_dir;
    opt.n_ctx      = st.cfg.max_ctx;
    opt.ubatch     = st.cfg.ubatch;
    opt.cache_mib  = st.cfg.cache_mib;
    opt.io_threads = st.cfg.io_threads;
    opt.verbose    = st.cfg.verbose;
    if (const char * tun = getenv("SMOL_TUNING")) opt.tuning = tun;

    std::string err;
    const double t_init0 = wall_now();
    bool init_ok = false;
    @autoreleasepool {
        init_ok = st.eng.init(opt, err);
    }
    if (!init_ok) {
        fprintf(stderr, "smol-server: engine init failed: %s\n", err.c_str());
        llama_model_free(st.lmodel);
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "[smol-server] engine ready in %.2fs (arch=%s model=%s alias=%s n_vocab=%d max_ctx=%d)\n",
            wall_now() - t_init0, st.eng.arch_name().c_str(), st.cfg.model_path.c_str(), st.cfg.alias.c_str(),
            st.eng.n_vocab(), st.cfg.max_ctx);

    // 3. Create POSIX TCP listening socket
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  handle_signal);
    signal(SIGTERM, handle_signal);

    int lfd = socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) {
        perror("socket");
        llama_model_free(st.lmodel);
        llama_backend_free();
        return 1;
    }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) st.cfg.port);
    if (st.cfg.host == "0.0.0.0" || st.cfg.host.empty()) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else if (inet_pton(AF_INET, st.cfg.host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "ink-server: invalid bind host: %s\n", st.cfg.host.c_str());
        close(lfd);
        llama_model_free(st.lmodel);
        llama_backend_free();
        return 1;
    }

    if (bind(lfd, (struct sockaddr *) &addr, sizeof(addr)) < 0) {
        perror("bind");
        close(lfd);
        llama_model_free(st.lmodel);
        llama_backend_free();
        return 1;
    }
    if (listen(lfd, 64) < 0) {
        perror("listen");
        close(lfd);
        llama_model_free(st.lmodel);
        llama_backend_free();
        return 1;
    }
    g_listen_fd.store(lfd);

    fprintf(stderr, "[ink-server] listening on http://%s:%d/v1 (model id: %s)\n",
            st.cfg.host.c_str(), st.cfg.port, st.cfg.alias.c_str());
    fflush(stderr);

    // 4. Accept loop (each client handled on a detached thread; /health & /v1/models never block on inference)
    while (!g_stop_requested.load()) {
        struct sockaddr_in peer;
        socklen_t peer_len = sizeof(peer);
        int cfd = accept(lfd, (struct sockaddr *) &peer, &peer_len);
        if (cfd < 0) {
            if (g_stop_requested.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &st).detach();
    }

    int rem_fd = g_listen_fd.exchange(-1);
    if (rem_fd >= 0) close(rem_fd);

    // Wait for any in-flight inference to finish before freeing engine & llama vocab
    {
        std::lock_guard<std::mutex> lk(st.infer_mu);
    }
    st.chat_tmpls.reset();
    llama_model_free(st.lmodel);
    llama_backend_free();
    fprintf(stderr, "[ink-server] shutdown complete\n");
    return 0;
}
