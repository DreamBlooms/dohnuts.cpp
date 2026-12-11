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
                   const std::filesystem::path & head_path)
        : back(backend) {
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

        id_option = back.single_token("<jev_option>");
        id_option_close = back.single_token("</jev_option>");
        id_single_decide = back.single_token("<single_decide>");
        name = config.value("version", std::string());
        name = name.empty() ? "lingdt" : "lingdt-" + name;
    }

    void plan(const std::string & id, const json & state, const json & question,
              std::vector<planned_row> & rows,
              std::vector<planned_question> & questions) const override {
        const std::string type = question.value("type", "choice");
        if (type == "slot" || type == "extract")
            throw std::invalid_argument("lingdt supports choice, noul and score only");
        planned_question q;
        q.id = id;
        q.first_row = rows.size();
        plan_choice(id, state, question, rows, q);
        questions.push_back(std::move(q));
    }

    std::vector<double> score(const planned_row & row) const override {
        back.decode(row.ids, -1, row.prefix, row.keep);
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

    runner & back;
    int head_dim = 0;
    double temperature = 1.0;
    double scale = 0.0;
    std::string name = "lingdt";
    linear query, key;
    int id_option = -1, id_option_close = -1, id_single_decide = -1;
};

} // namespace

std::unique_ptr<profile> make_lingdt_profile(runner & backend, const json & config,
                                             const std::filesystem::path & head_path) {
    return std::make_unique<lingdt_profile>(backend, config, head_path);
}

} // namespace dohnuts::side
