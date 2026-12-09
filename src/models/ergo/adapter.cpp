// Ergo adapter: registers the architecture, validates and describes the file from its `ergo.*` metadata, and loads the
// pack into an ErgoModel.
#include "models/ergo/adapter.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/model/route_flags.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/options.hpp"
#include "models/ergo/meta.hpp"
#include "models/ergo/model.hpp"

#include <cstdlib>
#include <optional>

namespace basalt::models::ergo {
namespace {

constexpr float kRoutePriorBare = 0.05f;   // --route-prior alone: on the biased score (a sigmoid plus its bias)

// Ergo's vocabulary has no pre-tokenizer: the text between two special tokens is one piece.
void whole_text(const char*, size_t size, std::vector<size_t>& ends) {
    ends.clear();
    ends.push_back(size);
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<ErgoModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "ergo"}; }

    // A call is <ctrl3>{"name":NAME,"arguments":{...}}<ctrl4>, written without spaces as the chat template writes it.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm f;
        f.call_open = "<ctrl3>";
        f.fn_mid = "{\"name\":{name},\"arguments\":";
        f.fn_close = "}";
        f.call_close = "<ctrl4>";
        f.json_args = true;
        f.json_name_only = true;
        f.trigger = "<ctrl3>";
        return f;
    }

    // Assistant<ctrl0><ctrl1>reasoning<ctrl2>answer<ctrl100>
    program::grammar::ReplyForm reply_form() const override {
        program::grammar::ReplyForm f;
        f.think_open = "<ctrl1>";
        f.think_close = "<ctrl2>";
        return f;
    }

    PreTokenizer pretokenizer() const override {
        PreTokenizer p;
        p.name = "ergo";
        p.split = whole_text;
        p.sentencepiece = true;
        return p;
    }
    program::GpuModes gpu_modes() const override { return {2, 0, 0}; }   // peer: a second card keeps and computes the most used experts
    int max_slots() const override { return 1; }   // one conversation

    bool parse_flag(const std::string& a, model::FlagArgs& args, program::CommonOptions& o, int& code) const override {
        if (a == "--diag-rows") o.diag_rows = std::atoi(args.next("--diag-rows"));
        else if (a == "--expert-profile-save") o.expert_profile_save = args.next("--expert-profile-save");
        else if (a == "--expert-profile-save-every") o.expert_profile_save_min = std::atof(args.next("--expert-profile-save-every"));
        else if (a == "--route-prior") return model::parse_route_flag(a, args, o.route, code);
        else if (a == "--spec-oracle") o.spec_oracle = args.next("--spec-oracle");
        else if (a == "--diag-teacher") o.diag_teacher = true;
        else return false;
        return true;
    }

    // A start with the --expert-profile-save file already there places from it.
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        uint64_t bytes = 0;
        if (!o.expert_profile_save.empty() && platform::file_size(o.expert_profile_save, bytes) && bytes > 0) o.expert_profile = o.expert_profile_save;
        return model::finish_route_flags(o, 0, kRoutePriorBare, "basalt ergo");
    }

    // <ctrl100> ends a turn and <eos> the text; no single token opens a turn (a role word and <ctrl0> do).
    model::TokenNames token_names() const override { return {{"<ctrl100>", "<eos>"}, "", "", "", "", ""}; }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::ergo
