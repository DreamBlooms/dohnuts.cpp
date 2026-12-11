// LingDT-Decision-Fast-1.0 (BailingMoeV3 backbone). The decision head is a
// float32 safetensors file, decision_head.safetensors, with the query/key linear
// maps for choice, noul and score.
//
//   choice / noul / score: h[<single_decide>] is the query, each
//   h[</jev_option>] is a key, score = dot(q,k)/sqrt(dim)/temperature.
//
// The Ling control ids are read from the tokenizer (never hard-coded).
#include "dohnuts/side/profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "dohnuts/side/common.hpp"

namespace dohnuts::side {
namespace {

// ── safetensors (F32 only) ───────────────────────────────────────────────────
struct st_tensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

std::map<std::string, st_tensor> load_safetensors(const std::filesystem::path & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open head: " + path.string());
    uint64_t header_size = 0;
    file.read(reinterpret_cast<char *>(&header_size), 8);
    if (!file) throw std::runtime_error("Truncated head: " + path.string());
    std::string header(header_size, '\0');
    file.read(header.data(), (std::streamsize) header_size);
    if (!file) throw std::runtime_error("Truncated head: " + path.string());
    const json meta = json::parse(header);
    const uint64_t data_start = 8 + header_size;

    std::map<std::string, st_tensor> out;
    for (auto it = meta.begin(); it != meta.end(); ++it) {
        const json & spec = it.value();
        const std::string dtype = spec.at("dtype").get<std::string>();
        if (dtype != "F32")
            throw std::runtime_error("Head tensor " + it.key() + " is " + dtype + ", expected F32");
        st_tensor tensor;
        for (const auto & dim : spec.at("shape")) tensor.shape.push_back(dim.get<int64_t>());
        const auto & offsets = spec.at("data_offsets");
        const uint64_t begin = offsets.at(0).get<uint64_t>();
        const uint64_t end = offsets.at(1).get<uint64_t>();
        if ((end - begin) % 4 != 0)
            throw std::runtime_error("Head tensor " + it.key() + " is not float32-sized");
        tensor.data.resize((end - begin) / 4);
        file.seekg((std::streamoff) (data_start + begin));
        file.read(reinterpret_cast<char *>(tensor.data.data()), (std::streamsize) (end - begin));
        if (!file) throw std::runtime_error("Truncated head tensor: " + it.key());
        out.emplace(it.key(), std::move(tensor));
    }
    return out;
}

struct linear {
    int out = 0;
    int in = 0;
    std::vector<float> weight;  // [out, in]
    std::vector<float> bias;    // [out]

    void load(const std::map<std::string, st_tensor> & tensors,
              const std::string & prefix, const std::string & file) {
        const auto w = tensors.find(prefix + ".weight");
        const auto b = tensors.find(prefix + ".bias");
        if (w == tensors.end() || b == tensors.end())
            throw std::runtime_error("Head " + file + " is missing " + prefix + ".*");
        if (w->second.shape.size() != 2 || b->second.shape.size() != 1)
            throw std::runtime_error("Head " + file + " has an unexpected " + prefix + " shape");
        out = (int) w->second.shape[0];
        in = (int) w->second.shape[1];
        if ((int64_t) b->second.shape[0] != out ||
            (int64_t) w->second.data.size() != (int64_t) out * in)
            throw std::runtime_error("Head " + file + " has inconsistent " + prefix + " sizes");
        weight = w->second.data;
        bias = b->second.data;
    }

    std::vector<double> apply(const float * h) const {
        std::vector<double> y((size_t) out);
        for (int d = 0; d < out; ++d) {
            const float * row = weight.data() + (size_t) d * in;
            double acc = bias[(size_t) d];
            for (int i = 0; i < in; ++i) acc += (double) row[i] * h[i];
            y[(size_t) d] = acc;
        }
        return y;
    }

    std::vector<double> apply(const std::vector<double> & h) const {
        std::vector<double> y((size_t) out);
        for (int d = 0; d < out; ++d) {
            const float * row = weight.data() + (size_t) d * in;
            double acc = bias[(size_t) d];
            for (int i = 0; i < in; ++i) acc += (double) row[i] * h[(size_t) i];
            y[(size_t) d] = acc;
        }
        return y;
    }
};

std::string escape_markers(std::string text) {
    static const char * const literals[] = {
        "<role>", "<tool_response>", "</tool_response>", "<tool_call>",
        "</tool_call>", "<arg_value>", "</arg_value>", "<arg_key>", "<slot_decide>",
    };
    for (const char * literal : literals) {
        const std::string from = literal;
        const std::string to = "\xEF\xBC\x9C" + from.substr(1);  // fullwidth '<'
        for (size_t pos = text.find(from); pos != std::string::npos;
             pos = text.find(from, pos + to.size()))
            text.replace(pos, from.size(), to);
    }
    return text;
}

std::string option_text(const std::string & name, const json & desc) {
    return is_empty(desc) ? name : name + ": " + render(desc);
}

class lingdt_profile final : public profile {
public:
    lingdt_profile(runner & backend, const json & config,
                   const std::filesystem::path & head_path, bool allow_multi)
        : back(backend), allow_multi_slot(allow_multi) {
        // --head may name the decision_head.safetensors file, the head directory,
        // or decision_head.json. The metadata falls back to --metadata.
        std::filesystem::path weights_path, meta_path;
        if (std::filesystem::is_directory(head_path)) {
            weights_path = head_path / "decision_head.safetensors";
            meta_path = head_path / "decision_head.json";
        } else if (head_path.extension() == ".json") {
            meta_path = head_path;
            weights_path = head_path.parent_path() / "decision_head.safetensors";
        } else {
            weights_path = head_path;
            meta_path = head_path.parent_path() / "decision_head.json";
        }
        json meta = config;
        if (std::filesystem::exists(meta_path)) {
            std::ifstream stream(meta_path);
            if (!stream) throw std::runtime_error("Cannot open " + meta_path.string());
            meta = json::parse(stream);
        }
        const int hidden = meta.value("hidden_size", back.hidden());
        head_dim = meta.value("head_dim", 256);
        temperature = meta.value("temperature", 1.0);
        if (temperature <= 0) temperature = 1.0;
        scale = 1.0 / std::sqrt((double) head_dim);

        const auto pointer = load_safetensors(weights_path);
        query.load(pointer, "query", "decision_head");
        key.load(pointer, "key", "decision_head");
        for (const linear * layer : {&query, &key}) {
            if (layer->in != hidden)
                throw std::runtime_error("Head hidden size does not match the model");
            if (layer->out != head_dim)
                throw std::runtime_error("Head dimension does not match decision_head.json");
        }

        // The slot head is optional: decision-only deployments need no span file.
        const std::filesystem::path head_dir = std::filesystem::is_directory(head_path)
            ? head_path : head_path.parent_path();
        const std::filesystem::path span_path = head_dir / "span_head.safetensors";
        has_span = std::filesystem::exists(span_path);
        if (has_span) {
            const auto span = load_safetensors(span_path);
            span_q.load(span, "q", "span_head");
            span_h.load(span, "h", "span_head");
            span_out.load(span, "out", "span_head");
            for (const linear * layer : {&span_q, &span_h}) {
                if (layer->in != hidden || layer->out != head_dim)
                    throw std::runtime_error("Span head size does not match the model");
            }
            if (span_out.out != 3 || span_out.in != head_dim)
                throw std::runtime_error("Span head output must be [3, head_dim]");
        }

        id_option = back.single_token("<jev_option>");
        id_option_close = back.single_token("</jev_option>");
        id_single_decide = back.single_token("<single_decide>");
        if (has_span) {
            id_ctx = back.single_token("<role>");
            id_q_open = back.single_token("<tool_response>");
            id_q_close = back.single_token("</tool_response>");
            id_s_open = back.single_token("<tool_call>");
            id_s_close = back.single_token("</tool_call>");
            id_c_open = back.single_token("<arg_value>");
            id_c_close = back.single_token("</arg_value>");
            id_br_open = back.single_token("<arg_key>");
            id_slot_decide = back.single_token("<slot_decide>");
        }
        name = config.value("version", std::string());
        name = name.empty() ? "lingdt" : "lingdt-" + name;
    }

    void plan(const std::string & id, const json & state, const json & question,
              std::vector<planned_row> & rows,
              std::vector<planned_question> & questions) const override {
        const std::string type = question.value("type", "choice");
        planned_question q;
        q.id = id;
        q.first_row = rows.size();
        if (type == "slot" || type == "extract") {
            if (!has_span)
                throw std::invalid_argument(
                    "slot questions need span_head.safetensors next to the decision head");
            plan_slot(id, state, question, rows, q);
        } else {
            plan_choice(id, state, question, rows, q);
        }
        questions.push_back(std::move(q));
    }

    std::vector<double> score(const planned_row & row) const override {
        back.decode(row.ids, -1, row.prefix, row.keep);
        if (row.slot_task) return score_slot(row);
        const float * h_decide = back.embeddings_at(row.slot_rel);
        const std::vector<double> q = query.apply(h_decide);
        std::vector<double> raw((size_t) row.n_options);
        for (int j = 0; j < row.n_options; ++j) {
            const std::vector<double> k = key.apply(back.embeddings_at(row.option_rel[(size_t) j]));
            double dot = 0;
            for (int d = 0; d < head_dim; ++d) dot += q[(size_t) d] * k[(size_t) d];
            raw[(size_t) j] = dot * scale / temperature;
        }
        return softmax(raw, 1.0);
    }

    json answer(const planned_question & q, const std::vector<double> &) const override {
        if (q.type != "slot") return json();
        const auto it = slot_answers.find(q.id);
        return it == slot_answers.end() ? json() : it->second;
    }

    json native(const planned_question & q, const std::vector<double> &,
                const std::vector<double> &, double) const override {
        (void) q;
        return json();
    }

    std::string model_name() const override { return name; }

private:
    void plan_choice(const std::string & id, const json & state, const json & question,
                     std::vector<planned_row> & rows, planned_question & q) const {
        const std::string type = question.value("type", "choice");
        const json criteria = question.contains("criteria") ? question.at("criteria")
                            : question.contains("options") ? question.at("options") : json();
        const std::string instructions = question.contains("instructions")
            ? render(question.at("instructions"))
            : question.contains("question") ? render(question.at("question")) : "";

        std::vector<std::string> names, options, legend;
        if (type == "noul" || type == "bool") {
            names = {"false", "true"};
            const json c = criteria.is_null() ? json::object() : criteria;
            const json no = c.contains("false") ? c.at("false") : json();
            const json yes = c.contains("true") ? c.at("true") : json();
            options = {is_empty(no) ? "no" : "no: " + render(no),
                       is_empty(yes) ? "yes" : "yes: " + render(yes)};
        } else if (type == "choice") {
            if (criteria.is_array()) {
                for (const auto & value : criteria) {
                    names.push_back(value.is_string() ? value.get<std::string>() : value.dump());
                    options.push_back(render(value));
                }
            } else if (criteria.is_object()) {
                for (auto c = criteria.begin(); c != criteria.end(); ++c) {
                    names.push_back(c.key());
                    options.push_back(option_text(c.key(), c.value()));
                }
            } else {
                throw std::invalid_argument("choice requires criteria");
            }
        } else if (type == "score") {
            json list = criteria;
            if (criteria.is_object()) {
                std::vector<std::pair<double, json>> ordered;
                for (auto c = criteria.begin(); c != criteria.end(); ++c)
                    ordered.emplace_back(std::stod(c.key()), c.value());
                std::sort(ordered.begin(), ordered.end(),
                          [](const auto & a, const auto & b) { return a.first < b.first; });
                list = json::array();
                for (const auto & entry : ordered) list.push_back(entry.second);
            }
            if (!list.is_array()) throw std::invalid_argument("score requires criteria");
            for (size_t k = 0; k < list.size(); ++k) {
                names.push_back(std::to_string(k));
                options.push_back(render(list[k]));
                legend.push_back(render(list[k]));
            }
        } else {
            throw std::invalid_argument("Unsupported decision type: " + type);
        }
        if (options.size() < 2 || options.size() > 255)
            throw std::invalid_argument("Each question requires 2-255 options");

        q.type = (type == "bool") ? "noul" : type;
        q.keys = names;
        q.legend = legend;
        q.n_rows = 1;

        planned_row row;
        row.n_options = (int) options.size();
        row.ids = back.tokenize(escape_markers(render(state) + instructions), true);
        const size_t limit = (size_t) std::max(1, back.max_length() - 1);
        if (row.ids.size() > limit) row.ids.resize(limit);
        for (int j = 0; j < row.n_options; ++j) {
            row.ids.push_back(id_option);
            const auto text = back.tokenize(escape_markers(options[(size_t) j]), true);
            row.ids.insert(row.ids.end(), text.begin(), text.end());
            row.ids.push_back(id_option_close);
            row.option_rel.push_back((int) row.ids.size() - 1);
        }
        row.ids.push_back(id_single_decide);
        row.slot_rel = (int) row.ids.size() - 1;
        rows.push_back(std::move(row));
    }

    void plan_slot(const std::string & id, const json & state, const json & question,
                   std::vector<planned_row> & rows, planned_question & q) const {
        const std::string content = question.contains("content")
            ? render(question.at("content")) : render(state);
        const std::string text = question.contains("question")
            ? render(question.at("question")) : std::string();

        std::vector<std::pair<std::string, std::string>> slots;
        if (question.contains("slots")) {
            const json & list = question.at("slots");
            if (list.is_object()) {
                for (auto it = list.begin(); it != list.end(); ++it)
                    slots.emplace_back(it.key(), render(it.value()));
            } else if (list.is_array()) {
                for (const auto & item : list) {
                    if (item.is_string()) slots.emplace_back(item.get<std::string>(), "");
                    else if (item.is_array() && !item.empty())
                        slots.emplace_back(item.at(0).get<std::string>(),
                                           item.size() > 1 ? render(item.at(1)) : "");
                    else if (item.is_object())
                        slots.emplace_back(item.value("slot", item.value("name", std::string())),
                                           render(item.contains("slot_desc")
                                                      ? item.at("slot_desc")
                                                      : item.value("desc", json(""))));
                }
            }
        }
        // The reference drops empty and duplicate names before building branches.
        {
            std::set<std::string> seen;
            std::vector<std::pair<std::string, std::string>> unique;
            unique.reserve(slots.size());
            for (auto & slot : slots) {
                if (slot.first.empty() || !seen.insert(slot.first).second) continue;
                unique.push_back(std::move(slot));
            }
            slots = std::move(unique);
        }
        if (slots.empty())
            throw std::invalid_argument("slot question requires a non-empty slots list");
        if (slots.size() > 1 && !allow_multi_slot)
            throw std::invalid_argument(
                "multi-slot extraction is experimental and disabled by default; "
                "request one slot at a time, or pass --allow-multi-slot to enable it");

        planned_row row;
        row.tag = id;
        row.ids.push_back(id_ctx);
        if (!text.empty()) {
            row.ids.push_back(id_q_open);
            const auto ids = back.tokenize(escape_markers(text), true);
            row.ids.insert(row.ids.end(), ids.begin(), ids.end());
            row.ids.push_back(id_q_close);
        }
        if (question.contains("history") && question.at("history").is_array()) {
            std::string lines;
            for (const auto & turn : question.at("history")) {
                if (turn.is_array() && turn.size() >= 2)
                    lines += (lines.empty() ? "" : "\n") + turn.at(0).get<std::string>() +
                             ": " + render(turn.at(1));
                else if (turn.is_object())
                    lines += (lines.empty() ? "" : "\n") +
                             turn.value("role", std::string()) + ": " +
                             render(turn.contains("text") ? turn.at("text")
                                                          : turn.value("content", json("")));
            }
            if (!lines.empty()) {
                row.ids.push_back(id_s_open);
                const auto ids = back.tokenize(escape_markers(lines), true);
                row.ids.insert(row.ids.end(), ids.begin(), ids.end());
                row.ids.push_back(id_s_close);
            }
        }
        row.ids.push_back(id_c_open);
        row.content_begin = (int) row.ids.size();
        const auto content_ids = back.tokenize(escape_markers(content), true);
        // The reference's content window is [c0, c1) and must be non-empty.
        if (content_ids.empty())
            throw std::invalid_argument("slot content must not be empty");
        row.ids.insert(row.ids.end(), content_ids.begin(), content_ids.end());
        row.content_end = (int) row.ids.size();
        row.ids.push_back(id_c_close);

        q.type = "slot";
        for (const auto & [slot_name, desc] : slots) {
            q.keys.push_back(slot_name);
            row.ids.push_back(id_br_open);
            const auto ids = back.tokenize(escape_markers(slot_query(content, slot_name, desc)), true);
            row.ids.insert(row.ids.end(), ids.begin(), ids.end());
            row.option_rel.push_back((int) row.ids.size());
            row.ids.push_back(id_slot_decide);
        }
        if (row.ids.empty() || row.ids.back() != id_slot_decide)
            throw std::invalid_argument("slot row must end with <slot_decide>");
        row.n_options = (int) slots.size();
        row.slot_task = true;
        row.slot_rel = row.option_rel.empty() ? -1 : row.option_rel[0];
        slot_names[id] = q.keys;
        rows.push_back(std::move(row));
        q.n_rows = 1;
    }

    std::vector<double> score_slot(const planned_row & row) const {
        const int c0 = row.content_begin;
        const int c1 = row.content_end;
        std::vector<std::vector<int>> labels((size_t) row.n_options);

        // The content hidden states are shared by every branch.
        std::vector<std::vector<double>> content_h;
        content_h.reserve((size_t) (c1 - c0));
        for (int t = c0; t < c1; ++t) content_h.push_back(span_h.apply(back.embeddings_at(t)));

        for (int k = 0; k < row.n_options; ++k) {
            const std::vector<double> qv = span_q.apply(back.embeddings_at(row.option_rel[(size_t) k]));
            for (const auto & hp : content_h) {
                std::vector<double> inter((size_t) head_dim);
                for (int d = 0; d < head_dim; ++d) {
                    const double x = hp[(size_t) d] * qv[(size_t) d];
                    // Exact GELU, matching torch.nn.functional.gelu (approximate='none').
                    inter[(size_t) d] = 0.5 * x * (1.0 + std::erf(x / 1.4142135623730951));
                }
                std::vector<double> logits = span_out.apply(inter);
                const int best = (int) (std::max_element(logits.begin(), logits.end()) - logits.begin());
                labels[(size_t) k].push_back(best);
            }
        }

        const auto names_it = slot_names.find(row.tag);
        json slots = json::object();
        for (int k = 0; k < row.n_options; ++k) {
            json spans = json::array();
            for (const auto & [start, end] : decode_bio(labels[(size_t) k])) {
                spans.push_back({{"start", start}, {"end", end},
                                 {"text", decode_span(row, c0 + start, c0 + end)}});
            }
            const std::string key = names_it == slot_names.end()
                ? std::to_string(k) : names_it->second[(size_t) k];
            slots[key] = spans;
        }
        slot_answers[row.tag] = {{"type", "slot"}, {"slots", std::move(slots)}};
        // The reference exposes no slot-level score, so there is no probability
        // vector to carry into answer().
        return {};
    }

    static std::vector<std::pair<int, int>> decode_bio(const std::vector<int> & labels) {
        std::vector<std::pair<int, int>> spans;
        int start = -1, end = -1;
        for (int t = 0; t <= (int) labels.size(); ++t) {
            const int label = t < (int) labels.size() ? labels[(size_t) t] : 2;
            if (label != 1) {
                if (start >= 0) spans.emplace_back(start, end);
                start = (label == 0) ? t : -1;
                end = (label == 0) ? t + 1 : -1;
            } else if (start < 0) {
                start = t;
                end = t + 1;
            } else {
                end = t + 1;
            }
        }
        return spans;
    }

    std::string decode_span(const planned_row & row, int begin, int end) const {
        std::string text;
        for (int i = begin; i < end; ++i) text += back.piece(row.ids[(size_t) i]);
        // Token pieces usually carry the leading space of the word; trim the
        // outer whitespace so the returned span reads like the source text.
        const auto first = text.find_first_not_of(" \t");
        const auto last = text.find_last_not_of(" \t");
        return first == std::string::npos ? std::string()
                                          : text.substr(first, last - first + 1);
    }

    // Python's _slot_query_text() tests the decoded characters against the CJK
    // block U+4E00..U+9FFF. Decoding the UTF-8 here keeps the same decision for
    // text that mixes CJK with other multi-byte characters.
    static bool has_cjk(const std::string & text) {
        size_t i = 0;
        while (i < text.size()) {
            const unsigned char lead = (unsigned char) text[i];
            size_t len = 0;
            uint32_t cp = 0;
            if (lead < 0x80) {
                len = 1;
                cp = lead;
            } else if ((lead & 0xE0) == 0xC0) {
                len = 2;
                cp = lead & 0x1F;
            } else if ((lead & 0xF0) == 0xE0) {
                len = 3;
                cp = lead & 0x0F;
            } else if ((lead & 0xF8) == 0xF0) {
                len = 4;
                cp = lead & 0x07;
            } else {
                ++i;
                continue;
            }
            if (i + len > text.size()) break;
            bool valid = true;
            for (size_t j = 1; j < len; ++j) {
                const unsigned char next = (unsigned char) text[i + j];
                if ((next & 0xC0) != 0x80) {
                    valid = false;
                    break;
                }
                cp = (cp << 6) | (next & 0x3F);
            }
            if (!valid) {
                ++i;
                continue;
            }
            if (cp >= 0x4E00 && cp <= 0x9FFF) return true;
            i += len;
        }
        return false;
    }

    static std::string slot_query(const std::string & content, const std::string & name,
                                  const std::string & desc) {
        std::string trimmed = desc;
        const auto first = trimmed.find_first_not_of(" \t");
        const auto last = trimmed.find_last_not_of(" \t");
        trimmed = first == std::string::npos ? "" : trimmed.substr(first, last - first + 1);
        const bool zh = has_cjk(content);
        std::string text = zh ? "抽取槽位“" + name + "”。" + trimmed
                              : "Extract the slot \"" + name + "\". " + trimmed;
        // Python's _slot_query_text() strips the assembled string; the trailing
        // space after the period would otherwise add an extra token (220).
        const auto end = text.find_last_not_of(" \t");
        return end == std::string::npos ? std::string() : text.substr(0, end + 1);
    }

    runner & back;
    int head_dim = 0;
    double temperature = 1.0;
    double scale = 0.0;
    std::string name = "lingdt";
    linear query, key;
    linear span_q, span_h, span_out;
    bool has_span = false;
    int id_option = -1, id_option_close = -1, id_single_decide = -1;
    int id_ctx = -1, id_q_open = -1, id_q_close = -1, id_s_open = -1, id_s_close = -1;
    int id_c_open = -1, id_c_close = -1, id_br_open = -1, id_slot_decide = -1;
    bool allow_multi_slot = false;
    mutable std::map<std::string, json> slot_answers;
    mutable std::map<std::string, std::vector<std::string>> slot_names;
};

} // namespace

std::unique_ptr<profile> make_lingdt_profile(runner & backend, const json & config,
                                             const std::filesystem::path & head_path,
                                             bool allow_multi_slot) {
    return std::make_unique<lingdt_profile>(backend, config, head_path, allow_multi_slot);
}

} // namespace dohnuts::side
