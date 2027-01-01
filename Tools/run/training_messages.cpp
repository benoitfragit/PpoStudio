// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The announcements of a training and the commands to run after it.
 */
#include "training_messages.hpp"

#include "demonstration_tools.hpp"
#include "training_checks.hpp"
#include "ppokit/core/imitation_settings.hpp"
#include "ppokit/demonstrations/demonstrations.hpp"
#include "ppokit/editor/imitation_progress.hpp"
#include "ppokit/editor/run_health.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/eval/evaluation.hpp"
#include "ppokit/live/datagram.hpp"
#include "ppokit/runtime/run_log.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/train_schema.hpp"
#include "ppokit/tools/project_build.hpp"
#include "ppokit/view/frames.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

namespace ppokit::tools {

namespace fs = std::filesystem;

namespace {

/** @brief Whether an observer is the project's Visualiseur: it sends what it reads to a "port". */
bool SendsFrames(schema::ObserverSpec const& observer)
{
    auto const config = nlohmann::json::parse(observer.config, nullptr, false);
    return config.is_object() && config.contains("port");
}

/**
 * @brief `path` as an argument of a line to copy: as it is when it has only letters, digits
 *        and `_ - . /` (the current folder, a file of it), between quotes otherwise.
 */
std::string PathArgument(fs::path const& path)
{
    std::string const text = path.string();
    bool const plain = !text.empty() && text.front() != '-'
        && std::all_of(text.begin(), text.end(), [](unsigned char const character) {
               return std::isalnum(character) != 0 || character == '_' || character == '-' || character == '.'
                   || character == '/';
           });
    return plain ? text : tools::QuotedPath(path);
}

/** @brief The library of the project's Visualiseur, the view ppokit-viewer draws with; empty without one. */
fs::path VisualiserLibrary(RunSetup const& setup)
{
    for (schema::ObserverSpec const& observer : setup.graphs.observers)
    {
        if (observer.component.library && SendsFrames(observer)) return observer.component.library->Path();
    }
    return {};
}

} // namespace

void AnnounceLiveView(RunSetup const& setup)
{
    for (schema::ObserverSpec const& observer : setup.graphs.observers)
    {
        if (!SendsFrames(observer)) continue;
        std::vector<view::FramePort> ports;
        for (schema::ObservedInput const& input : observer.inputs)
            ports.push_back({input.port, static_cast<std::uint32_t>(input.size)});
        std::size_t const bytes = view::FrameWriter::SizeOf(ports, setup.environment->Info().agentCapacity);
        if (bytes <= live::MaximumDatagram) continue;
        std::cout << "The live view cannot show this world (" << bytes << " bytes per frame, " << live::MaximumDatagram
                  << " at most): record a replay." << std::endl;
        return;
    }
}

void AnnounceApart(std::size_t environments, std::size_t threads)
{
    std::cout << "Collecting from " << environments << " environments, each with its own random generator, on " << threads
              << (threads == 1 ? " thread." : " threads.") << std::endl;
}

void AnnounceCollection(RunSetup const& setup, TrainingEnvironments const& environments)
{
    if (environments.Count() == 1)
    {
        return;
    }
    std::cout << "Collecting from " << environments.Count() << " environments on " << environments.Threads()
              << (environments.Threads() == 1 ? " thread." : " threads.");
    if (environments.ThreadsConsidered() != 0)
    {
        std::cout << " The first steps tell whether " << environments.ThreadsConsidered() << " threads would pay.";
    }
    if (setup.environment->Info().parallelInstances == 0)
    {
        std::cout << " The environment library " << setup.environment->Path().filename().string()
                  << " does not declare parallel instances: its environments step one after the other.";
    }
    std::cout << std::endl;
}

void PrintNextSteps(RunSetup const& setup, Options const& options)
{
    auto const& suites = setup.suites;
    auto const duringTraining = [](eval::EvaluationSuite const& suite) { return suite.everyUpdates != 0; };
    auto const confirmation = std::find_if_not(suites.begin(), suites.end(), duringTraining);
    auto const followed = std::find_if(suites.begin(), suites.end(), duringTraining);
    std::string const project = PathArgument(options.project);
    std::cout << "Next:\n";
    // eval needs a suite; a project without one has play.
    if (!suites.empty())
        std::cout << "  evaluate it:  ppokit-run eval --project " << project
                  << (confirmation == suites.end() ? std::string() : " --suite " + confirmation->name) << '\n';
    fs::path view = VisualiserLibrary(setup);
    if (view.empty() || suites.empty())
    {
        std::cout << "  play it:      ppokit-run play --project " << project << std::endl;
        return;
    }
    // Beside project.json, the viewer finds it by its name, as project.json and network.json do.
    std::error_code error;
    if (fs::equivalent(view.parent_path(), setup.project.root, error)) view = setup.project.root / view.stem();
    std::string const& suite = (followed == suites.end() ? suites.front() : *followed).name;
    std::cout << "  watch it:     ppokit-run eval --replay --xray --project " << project << " --suite " << suite << '\n'
              << "                ppokit-viewer --view " << PathArgument(view.lexically_normal()) << " --replay "
              << PathArgument(eval::EvaluationReportPath(setup.project.Checkpoints(), suite).replace_extension(".ppkr")
                      .lexically_normal())
              << std::endl;
}

void AnnounceImitation(RunSetup const& setup, Options const& options)
{
    if (!options.noCurriculum && (setup.project.RunsCommonCurriculum() || !options.curriculum.empty()))
    {
        throw UsageError("imitation learns from demonstrations, not from stages: switch the curriculum off (--no-curriculum, or "
                         "its switch in Studio)");
    }
    demonstrations::Demonstrations const lines = demonstrations::LoadDemonstrations(setup.project.root, setup.task);
    std::vector<std::uint8_t> const aside =
        demonstrations::KeptAside(lines, setup.plan.imitation.Whole(core::ImitationParameter::ValidationEvery));
    auto const kept = std::count(aside.begin(), aside.end(), std::uint8_t{1});
    std::cout << "Learning from " << aside.size() - static_cast<std::size_t>(kept) << " demonstrated episodes, " << kept
              << " more kept aside to check the copy:\n";
    tools::PrintDemonstrations(std::cout, lines, setup.task);
    if (kept == 0)
        std::cout << "Nothing is kept aside: the agreement below is measured on what the agent learns from. Only the tests, where it "
                     "plays, will say what the copy is worth. Record several episodes to have a check.\n";
}

void AnnounceFilling(RunSetup const& setup, bool resumed)
{
    std::size_t const filling = FillingUpdates(setup, resumed);
    if (filling == 0) return;
    std::cout << (filling == 1 ? "The first update of this session only fills" : "The first " + std::to_string(filling)
            + " updates of this session only fill")
              << " the replay memory: the agent plays and learns nothing yet.\n";
}

void PrintCopyScore(schema::Project const& project)
{
    runtime::RunLog const journal = runtime::LoadRunLog(project.Journal());
    std::optional<editor::CopyScore> const score = editor::ScoreOfCopy(journal, project.Evaluations(), project.Checkpoints());
    std::vector<editor::HealthCard> const cards = editor::RunHealth(journal);
    if (!cards.empty() && cards.front().health == editor::Health::Watch) std::cout << cards.front().message << '\n';
    if (score) std::cout << score->Sentence() << " (" << score->metric << " on '" << score->suite << "')\n";
}

} // namespace ppokit::tools
