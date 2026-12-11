// Profile interface for the side decision models. Each profile turns a request
// into scored rows and maps the row scores back to the Dohnuts answer shape.
#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "dohnuts/side/runner.hpp"

namespace dohnuts::side {

using json = nlohmann::ordered_json;

// One decoded row and the positions its readout needs.
struct planned_row {
    std::vector<int32_t> ids;
    std::vector<int> option_rel;   // per-option hidden-state positions (kev)
    int slot_rel = -1;             // logits position (decider) or decide position (kev)
    int n_options = 0;
    int content_begin = -1;        // lingdt slot: first token of the content window
    int content_end = -1;          // lingdt slot: one past the content window
    bool slot_task = false;        // lingdt: score this row with the BIO span head
    std::string tag;               // lingdt: request question id for the span cache
    std::vector<int> letters;      // per-option label token ids (decider)
    size_t prefix = 0;             // leading state tokens, shared by rows of one request
    bool keep = false;             // reuse or checkpoint the prefix (multi-row requests)
    double temperature = 0.0;      // per-row override (jet fits one temperature per type); 0 = profile default
};

// One request question; a Score question may expand to several rows.
struct planned_question {
    std::string id;
    std::string type;
    std::vector<std::string> keys;
    std::vector<std::string> legend;
    bool isolated = false;
    size_t first_row = 0;
    size_t n_rows = 1;
};

class profile {
public:
    virtual ~profile() = default;

    // Renders one question into one or more rows. `id` is the request key.
    virtual void plan(const std::string & id, const json & state, const json & question,
                      std::vector<planned_row> & rows,
                      std::vector<planned_question> & questions) const = 0;

    // Plans every question of one request. The default calls plan() once per
    // question; thisthat overrides it because its prompt numbers the questions
    // and shares one context across them.
    virtual void plan_request(const json & state, const json & questions,
                              std::vector<planned_row> & rows,
                              std::vector<planned_question> & out) const {
        for (auto it = questions.begin(); it != questions.end(); ++it)
            plan(it.key(), state, it.value(), rows, out);
    }

    // Scores one row: a probability distribution over its options.
    virtual std::vector<double> score(const planned_row & row) const = 0;

    // When non-null, replaces the shared Dohnuts answer shape for this question.
    // Lets a profile emit an exact foreign shape (the official llama.cpp
    // /v1/systemone answer). The default returns null and uses the common shape.
    virtual json answer(const planned_question & question,
                        const std::vector<double> & p) const {
        (void) question; (void) p;
        return json();
    }

    // Profile-native fields, added to the common answer under "native".
    virtual json native(const planned_question & question,
                        const std::vector<double> & p,
                        const std::vector<double> & level_fit,
                        double fit_mass) const = 0;

    virtual std::string model_name() const = 0;
};

// Builds the profile for a model, loading its config and weights.
std::unique_ptr<profile> make_decider_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_tev1_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_thisthat_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_jet_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_jpt_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_neohorsejev_profile(runner & backend, const json & config,
                                               const std::filesystem::path & head_path);
std::unique_ptr<profile> make_kev_profile(runner & backend, const json & config,
                                          const std::filesystem::path & head_path);
std::unique_ptr<profile> make_jad_profile(runner & backend, const json & config);
std::unique_ptr<profile> make_lingdt_profile(runner & backend, const json & config,
                                             const std::filesystem::path & head_path,
                                             bool allow_multi_slot = false);

} // namespace dohnuts::side
