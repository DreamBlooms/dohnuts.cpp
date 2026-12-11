// Side decision-model profiles. Dohnuts is the core model and the only one
// with vision; decider and kev share the Qwen3.5 backbone but use a different
// readout and prompt, so they are kept behind this switch instead of forking
// the core engine.
#pragma once

#include <string>

namespace dohnuts {

enum class model_profile {
    dohnuts,   // pointer head: logit = dot(head, hidden at the candidate marker)
    decider,   // LM head: option-letter logits read at the "Answer: (" slot
    kev,       // bilinear pointer head over the decide and option-end markers
    tev1,      // LM head: option-letter logits after the chat decision prompt
    thisthat,  // LM head: option-letter logits at the "Answer: (" slot of the typed prompt
    jet,       // LM head: option-letter logits after the chat decision prompt, per-type temperature
    jpt,       // LM head: option-letter logits after the chat decision prompt, single temperature
    neohorsejev,  // bilinear pointer head over the decide and option-end markers (kev readout), FIM prompt
    jad,       // LLaDA-MoE: option-letter logits at a mask slot in the assistant turn (non-causal)
    lingdt,    // LingDT: bilinear pointer head (choice/noul/score)
    official,  // Official SystemOne Support: official llama.cpp decision GGUF ("systemone" template + <arch>.decision.*)
};

// Parses "dohnuts", "decider", "kev", "tev1", "thisthat", "jet", "jpt",
// "neohorsejev", "jad", "lingdt" or "official". Throws std::invalid_argument
// otherwise.
model_profile profile_from_string(const std::string & value);

// The canonical name used in metadata and diagnostics.
const char * profile_name(model_profile profile);

// A note when official llama.cpp now covers this profile (same model or an
// equivalent readout), so callers can steer users to --profile official.
// Empty when the profile is not deprecated.
std::string profile_deprecation(model_profile profile);

} // namespace dohnuts
