// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file improve_tools.hpp
 * @brief From a copy to a training that improves it: the training.json written, and what it replaced, kept.
 */
#pragma once

#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/project.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/schema/train_schema.hpp"

#include <filesystem>
#include <iosfwd>
#include <string>
#include <vector>

namespace ppokit::tools {

/** @brief Where `ppokit-run improve` puts the copy, and the training.json that made it: beside the demonstrations. */
inline constexpr char const* CopyPolicyFile = "demonstrations/copy.ppokit";
inline constexpr char const* CopyTrainingFile = "demonstrations/copy.training.json";

/** @brief What `ppokit-run improve` was asked. */
struct ImproveRequest final
{
    /** @brief The policy to start from. */
    std::filesystem::path policy;
    /** @brief "ppo" or "sac"; empty: the one the networks of the project are made for. */
    std::string algorithm;
    /** @brief A training.json whose settings the training takes; empty: demonstrations::FormerTrainingFile, else the defaults. */
    std::filesystem::path settings;
};

/**
 * @brief Puts the copy in its place, then (WriteTraining) the training.json that goes on from it; puts everything back unless Keep is called.
 * @details The learner reads its files, and those of the blocks of network.json, in the folder of the project: it can be tried
 * only once training.json is there.
 */
class PreparedImprovement final
{
public:
    /** @throws std::runtime_error with what to do; the project is then as it was. */
    PreparedImprovement(schema::Project const& project, schema::TaskSchema const& task, schema::BlockGraphSchema const& graphs,
        ImproveRequest const& request);
    ~PreparedImprovement();
    PreparedImprovement(PreparedImprovement const&) = delete;
    PreparedImprovement& operator=(PreparedImprovement const&) = delete;

    /** @brief What training.json will say. */
    schema::TrainingPlan const& Plan() const noexcept { return plan_; }
    void WriteTraining();
    void Keep() noexcept { kept_ = true; }
    /** @brief What was decided and why, for a terminal. */
    void Describe(std::ostream& stream) const;

private:
    /** @brief A file as it was. */
    struct Former final
    {
        std::filesystem::path file;
        bool existed = false;
        std::string content;
    };

    void Write(std::filesystem::path const& file, std::string const& content);
    void Undo() noexcept;

    std::vector<Former> former_;
    std::filesystem::path training_;
    std::string text_;
    schema::TrainingPlan plan_;
    std::string algorithm_;
    std::string reason_;
    /** @brief The demonstrations are remembered; else why not, when they could have been. */
    bool demonstrations_ = false;
    std::string withoutDemonstrations_;
    /** @brief Where the settings come from, when they are not the defaults of the algorithm. */
    std::string settings_;
    /** @brief A file with other settings of the algorithm, which were not taken; empty in general. */
    std::filesystem::path aside_;
    bool kept_ = false;
};

/**
 * @brief Refuses demonstrations whose rewards were counted with other weights than `weights`, those the training starts with.
 * @details Only for a recording of ppokit-run, which keeps the weights beside it: nothing is known of another file.
 * @param resumed Warns instead: weights may change during a training.
 */
void CheckDemonstratedWeights(schema::Project const& project, schema::TaskSchema const& task, std::vector<double> const& weights,
    bool resumed);

} // namespace ppokit::tools
