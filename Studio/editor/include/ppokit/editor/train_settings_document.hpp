// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file include/ppokit/editor/train_settings_document.hpp
 * @brief The PPO parameters and probes of a train.json, as the studio edits them (no GUI).
 * @details The document holds the "algorithm" key, the "ppo" and "probes" sections, and that of the algorithm. Every other
 * section is kept exactly as it was. A parameter is either set in the file or
 * left to its default: Reset removes it from the file rather than writing the default,
 * so that a later change of default reaches every run that did not choose a value.
 *
 * CheckPpoParameters explains, in plain words, how the values fit together: the horizon
 * that gamma implies, a minibatch larger than the rollout, a very large learning rate...
 */
#pragma once

#include "ppokit/core/ppo_parameters.hpp"
#include "ppokit/editor/algorithm_catalog.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ppokit::editor {

/** @brief The PPO section of one train.json, with edit and save. */
class TrainSettingsDocument final
{
public:
    /**
     * @brief Document of a train.json text; an empty text starts a new file.
     * @throws schema::SchemaError for a malformed file or an invalid PPO value.
     */
    static TrainSettingsDocument Open(std::string_view text, std::string_view sourceName);
    /** @brief Reads `path`; a missing file starts a new one (written by Save). */
    static TrainSettingsDocument Load(std::filesystem::path const& path);

    core::PpoParameterValues const& Values() const noexcept { return values_; }
    /** @brief Whether the file sets this parameter (otherwise it takes its default). */
    bool IsSet(core::PpoParameter parameter) const noexcept { return set_[Index(parameter)]; }
    /** @brief Whether the training goes on from a copy (training.json "improve"). */
    bool Improves() const { return !Improvement().is_null(); }
    /** @brief Whether SAC also learns from the demonstrations. */
    bool RemembersDemonstrations() const { return Improves() && Improvement().contains("demonstrations"); }
    /** @brief Back to a training from zero: removes the "improve" section. */
    void StartFromZero();
    /** @brief Changes since the last Open or Save. */
    bool Dirty() const noexcept { return text_ != savedText_; }

    /**
     * @brief Sets a value, constrained to the parameter's range, and writes it in the file.
     * @param continuing True while the same gesture goes on (a slider being dragged): the
     *        whole gesture is undone at once.
     */
    void Set(core::PpoParameter parameter, double value, bool continuing = false);
    /** @brief Back to the default: the parameter leaves the file. */
    void Reset(core::PpoParameter parameter);
    /** @brief The algorithm the file names when it has settings of its own; null for PPO and MAPPO. */
    AlgorithmEntry const* Algorithm() const noexcept { return own_.algorithm; }
    /** @brief Chooses an entry of AlgorithmCatalog, or null for PPO. The settings of the others wait, in FormerSettingsFile once saved. */
    void UseAlgorithm(AlgorithmEntry const* algorithm);
    /** @brief The settings of Algorithm(), by their position in its catalog: as those of PPO above. */
    double OwnValue(std::size_t index) const { return Own().values.at(index); }
    bool OwnIsSet(std::size_t index) const { return Own().set.at(index); }
    std::vector<double> const& OwnValues() const { return Own().values; }
    void SetOwn(std::size_t index, double value, bool continuing = false);
    void ResetOwn(std::size_t index);

    /** @brief Every parameter back to its default. */
    void ResetAll();

    /** @brief Updates between two probed updates; 0 when the probes are off. */
    std::size_t ProbeEvery() const noexcept { return probeEvery_; }
    /** @brief Probes every `every` updates; 0 turns them off (the section leaves the file). */
    void SetProbeEvery(std::size_t every);

    /** @brief Whether each environment has its own generator ("random": "per_environment"): PPO and MAPPO alone read it. */
    bool RandomPerEnvironment() const { return others_.contains("random"); }
    /** @brief Gives each environment its own generator, or one to all. */
    void SetRandomPerEnvironment(bool own);

    bool CanUndo() const noexcept { return !undo_.empty(); }
    bool CanRedo() const noexcept { return !redo_.empty(); }
    void Undo();
    void Redo();

    /** @brief The train.json the document would write. */
    std::string const& Text() const noexcept { return text_; }
    /**
     * @brief Validates and writes Text() to `path` atomically; the document is then clean.
     * @details When the project turns to imitation, the settings it had are first kept beside the demonstrations
     * (demonstrations::FormerTrainingFile): the training that improves the copy takes them back. The settings of
     * the algorithms not chosen, when they changed, go into FormerSettingsFile: Load takes them back. The section
     * of PPO stays in `path`; its file is written for the "random" key alone, which the other algorithms refuse.
     * @throws schema::SchemaError if the training parser refuses the settings.
     * @throws std::runtime_error if settings are to go into a FormerSettingsFile that cannot be read: it is not replaced.
     */
    void Save(std::filesystem::path const& path);

private:
    struct Settings final
    {
        std::vector<double> values;
        std::vector<bool> set;
    };
    /** @brief The choice of an algorithm, and the settings of each entry of AlgorithmCatalog. */
    struct OwnSettings final
    {
        AlgorithmEntry const* algorithm = nullptr;
        std::vector<Settings> all;
        /** @brief The "improve" section as the file gave it; null without one. PPO and SAC alone read it. */
        nlohmann::ordered_json improve;
        OwnSettings();
        std::size_t Position() const;
    };
    Settings const& Own() const { return own_.all.at(own_.Position()); }
    Settings& Own() { return own_.all.at(own_.Position()); }

    /** @brief What an undo restores. */
    struct State final
    {
        core::PpoParameterValues values;
        std::array<bool, core::PpoParameterCount> set{};
        std::size_t probeEvery = 0;
        OwnSettings own;
        bool randomPerEnvironment = false;
    };

    static std::size_t Index(core::PpoParameter parameter) noexcept { return static_cast<std::size_t>(parameter); }
    State Current() const { return {values_, set_, probeEvery_, own_, RandomPerEnvironment()}; }
    void KeepRandom(bool own);
    /** @brief Keeps the current state for Undo, before a change. */
    void Remember();
    void Restore(State const& state);
    void ReadOwn();
    void RecallOthers(std::filesystem::path const& path);
    /** @brief The settings of `entry` that a FormerSettingsFile holds. @throws std::runtime_error naming a file that cannot be read. */
    static OwnSettings ReadFormer(std::filesystem::path const& file, AlgorithmEntry const& entry);
    bool OtherChanged(AlgorithmEntry const& entry, std::filesystem::path const& file) const;
    void WriteFormer(std::filesystem::path const& file, AlgorithmEntry const* algorithm) const;
    /** @brief The "improve" section as the algorithm chosen reads it; null when it reads none. */
    nlohmann::ordered_json Improvement() const;
    /** @brief Rebuilds text_ from the kept sections and the current values. */
    void Render();

    /** @brief The file's root without the sections this document edits. */
    nlohmann::ordered_json others_;
    core::PpoParameterValues values_;
    std::array<bool, core::PpoParameterCount> set_{};
    std::size_t probeEvery_ = 0;
    OwnSettings own_;
    /** @brief The same as the files hold them, and RandomPerEnvironment(): at the last Load or Save. */
    OwnSettings kept_;
    bool keptRandom_ = false;
    std::string text_;
    std::string savedText_;
    std::vector<State> undo_;
    std::vector<State> redo_;
};

/** @brief Where the settings of an algorithm left are kept, beside training.json: "training.sac.json". */
std::filesystem::path FormerSettingsFile(std::filesystem::path const& training, std::string const& algorithm);

/** @brief How much a remark matters. */
enum class AdviceLevel : std::uint8_t
{
    /** @brief What the values mean, for a reader who is learning PPO. */
    Info,
    /** @brief A combination that usually trains badly or slowly. */
    Warning,
};

/** @brief One remark on the parameters, shown next to them in the studio. */
struct PpoAdvice final
{
    AdviceLevel level = AdviceLevel::Info;
    /** @brief The parameters the remark is about, highlighted by the editor. */
    std::vector<core::PpoParameter> parameters;
    std::string message;
};

/** @brief Plain-language remarks on how the values fit together, most important first. */
std::vector<PpoAdvice> CheckPpoParameters(core::PpoParameterValues const& values);

} // namespace ppokit::editor
