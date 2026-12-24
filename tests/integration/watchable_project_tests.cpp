// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/watchable_project_tests.cpp
 * @brief A project that can be watched, without a window: its task declares a world, its
 *        environment publishes it, its network.json wires a Visualiseur observer to it and
 *        the Visualiseur's view draws a frame of it.
 * @details One run checks one project:
 * @verbatim
 *   PPOKitWatchableTests <project folder> <environment library> <Visualiseur library>
 * @endverbatim
 * It also checks that asking for the world changes nothing else: two environments of the
 * same seed, one stepped with a world buffer and one without, give the same observations,
 * rewards and episode ends. Nothing here says that a policy learns the task.
 */
#include "ppokit/component/native_module.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/block_graph_schema.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/frames.hpp"
#include "ppokit/view/view_library.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

/** @brief Seed of the two environments compared. */
constexpr std::uint64_t Seed = 11;
/** @brief Steps played; an episode that ends starts again. */
constexpr std::size_t Steps = 300;
/** @brief Size of the recording canvas, in pixels. */
constexpr float CanvasWidth = 1280.F;
constexpr float CanvasHeight = 720.F;
/** @brief Size of the buffer a view writes its creation error to. */
constexpr std::size_t ErrorSize = 256;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

/** @brief What a view drew in one frame. */
struct Recording final
{
    std::size_t shapes = 0;
    std::vector<std::string> texts;
    /** @brief Whether every shape and text started inside the canvas. */
    bool inside = true;

    void Place(float x, float y) noexcept
    {
        inside = inside && x >= -CanvasWidth && x <= 2.F * CanvasWidth && y >= -CanvasHeight && y <= 2.F * CanvasHeight;
    }
};

Recording& Of(void* context) noexcept
{
    return *static_cast<Recording*>(context);
}

void RecordClear(void*, PpokitColor) {}
void RecordLine(void* context, float x, float y, float, float, float, PpokitColor)
{
    ++Of(context).shapes;
    Of(context).Place(x, y);
}
void RecordCircle(void* context, float x, float y, float, int, PpokitColor)
{
    ++Of(context).shapes;
    Of(context).Place(x, y);
}
void RecordRectangle(void* context, float x, float y, float, float, int, PpokitColor)
{
    ++Of(context).shapes;
    Of(context).Place(x, y);
}
void RecordTriangle(void* context, float x, float y, float, float, float, float, PpokitColor)
{
    ++Of(context).shapes;
    Of(context).Place(x, y);
}
void RecordText(void* context, char const* text, float x, float y, float, PpokitColor)
{
    Of(context).texts.emplace_back(text);
    Of(context).Place(x, y);
}
float MeasureText(void*, char const* text, float size)
{
    return static_cast<float>(std::char_traits<char>::length(text)) * size * 0.5F;
}

/** @brief The 2D drawing functions of a view, recorded; a watchable template draws in 2D. */
PpokitDraw RecordingDraw(Recording& recording)
{
    PpokitDraw draw{};
    draw.context = &recording;
    draw.width = CanvasWidth;
    draw.height = CanvasHeight;
    draw.clear = &RecordClear;
    draw.line2d = &RecordLine;
    draw.circle2d = &RecordCircle;
    draw.rectangle2d = &RecordRectangle;
    draw.text2d = &RecordText;
    draw.triangle2d = &RecordTriangle;
    draw.measureText = &MeasureText;
    return draw;
}

/** @brief Whether one of the texts drawn contains `part`. */
bool Wrote(Recording const& recording, std::string const& part)
{
    for (std::string const& text : recording.texts)
    {
        if (text.find(part) != std::string::npos)
        {
            return true;
        }
    }
    return false;
}

/** @brief The buffers of one environment for one step. */
struct StepBuffers final
{
    explicit StepBuffers(PpokitEnvironmentInfo const& info)
        : observations(std::size_t{info.agentCapacity} * info.observationSize),
          available(info.agentCapacity),
          world(std::size_t{info.agentCapacity} * info.worldSize),
          rewards(info.agentCapacity),
          channels(std::size_t{info.agentCapacity} * info.rewardChannels)
    {
    }

    std::vector<float> observations;
    std::vector<std::uint8_t> available;
    std::vector<float> world;
    std::vector<double> rewards;
    std::vector<double> channels;
};

/** @brief A fixed action that changes with the step and the agent, inside the bounds of every head. */
std::vector<float> ActionsOf(PpokitEnvironmentInfo const& info, std::size_t step)
{
    std::vector<float> actions(std::size_t{info.agentCapacity} * info.actionSize);
    for (std::size_t index = 0; index < actions.size(); ++index)
    {
        actions[index] = static_cast<float>((step / 7 + index) % 2);
    }
    return actions;
}

/**
 * @brief Steps two environments of the same seed, one with a world buffer and one without.
 * @return The last world row published, for the view; empty when the two runs differ.
 */
std::vector<float> PlayWithAndWithoutWorld(std::shared_ptr<environment::EnvironmentLibrary const> const& library,
    std::filesystem::path const& project)
{
    environment::Environment watched(library, project, Seed);
    environment::Environment blind(library, project, Seed);
    StepBuffers seen(library->Info());
    StepBuffers unseen(library->Info());
    watched.Reset(seen.observations.data(), seen.available.data(), seen.world.data());
    blind.Reset(unseen.observations.data(), unseen.available.data(), nullptr);
    bool same = seen.observations == unseen.observations && seen.available == unseen.available;
    bool moved = false;
    std::vector<float> const first = seen.world;
    for (std::size_t step = 0; step < Steps && same; ++step)
    {
        std::vector<float> const actions = ActionsOf(library->Info(), step);
        runtime::StepEnd const end = watched.Step(actions.data(), seen.observations.data(), seen.available.data(),
            seen.world.data(), seen.rewards.data(), seen.channels.data());
        runtime::StepEnd const other = blind.Step(actions.data(), unseen.observations.data(),
            unseen.available.data(), nullptr, unseen.rewards.data(), unseen.channels.data());
        same = end == other && seen.observations == unseen.observations && seen.available == unseen.available
            && seen.rewards == unseen.rewards && seen.channels == unseen.channels;
        moved = moved || seen.world != first;
        if (end != runtime::StepEnd::Running)
        {
            watched.Reset(seen.observations.data(), seen.available.data(), seen.world.data());
            blind.Reset(unseen.observations.data(), unseen.available.data(), nullptr);
        }
    }
    Check(same, "the environment gives the same observations, rewards and ends with and without a world buffer");
    Check(moved, "the world changes while the episode is played");
    return same ? seen.world : std::vector<float>{};
}

/** @brief The Visualiseur observer of network.json: the one with a port, as the studio looks for it. */
schema::ObserverSpec const* VisualiseurObserver(schema::BlockGraphSchema const& graphs)
{
    for (schema::ObserverSpec const& observer : graphs.observers)
    {
        if (observer.config.find("\"port\"") != std::string::npos && observer.component.library)
        {
            return &observer;
        }
    }
    return nullptr;
}

/** @brief Whether the observer reads every world group of the task, each on a port of its name. */
bool ReadsTheWholeWorld(schema::ObserverSpec const& observer, schema::InputLayout const& world)
{
    for (schema::ObservationGroup const& group : world.groups)
    {
        bool found = false;
        for (schema::ObservedInput const& input : observer.inputs)
        {
            found = found
                || (input.port == group.name && input.source == "world." + group.name && input.size == group.Size());
        }
        if (!found)
        {
            return false;
        }
    }
    return true;
}

/** @brief A view of the library, destroyed with the object. */
class OpenView final
{
public:
    explicit OpenView(PpokitViewApi const& api) : api_(api)
    {
        std::array<char, ErrorSize> error{};
        view_ = api_.create("{}", error.data(), error.size());
        Check(view_ != nullptr, std::string("the view is created: ") + error.data());
    }
    ~OpenView()
    {
        if (view_ != nullptr)
        {
            api_.destroy(view_);
        }
    }
    OpenView(OpenView const&) = delete;
    OpenView& operator=(OpenView const&) = delete;

    bool Valid() const noexcept { return view_ != nullptr; }

    void Receive(unsigned char const* frame, std::size_t size) const { api_.receive(view_, frame, size); }

    Recording Render() const
    {
        Recording recording;
        PpokitDraw const draw = RecordingDraw(recording);
        api_.render(view_, &draw);
        return recording;
    }

private:
    PpokitViewApi const& api_;
    void* view_ = nullptr;
};

/** @brief The view draws a frame of the world, and says it waits when it has none. */
void ViewDrawsTheWorld(std::string const& visualiser, schema::TaskSchema const& task, std::vector<float> const& world)
{
    std::shared_ptr<view::ViewLibrary const> const library = view::ViewLibrary::Open(visualiser);
    OpenView const view(library->Find(""));
    if (!view.Valid())
    {
        return;
    }
    Recording const before = view.Render();
    Check(Wrote(before, "waiting"), "without a frame the view says it is waiting");

    // The frame eval --replay records: one port per world group, one row per agent.
    auto const agents = static_cast<std::uint32_t>(task.maximumAgents);
    std::vector<view::FramePort> ports;
    std::vector<std::vector<float>> values;
    for (schema::ObservationGroup const& group : task.world->groups)
    {
        ports.push_back({group.name, static_cast<std::uint32_t>(group.Size())});
        std::vector<float> column;
        for (std::size_t agent = 0; agent < agents; ++agent)
        {
            auto const row = world.begin() + static_cast<std::ptrdiff_t>(agent * task.world->size + group.offset);
            column.insert(column.end(), row, row + static_cast<std::ptrdiff_t>(group.Size()));
        }
        values.push_back(std::move(column));
    }
    std::vector<float const*> pointers;
    for (std::vector<float> const& column : values)
    {
        pointers.push_back(column.data());
    }
    view::FrameWriter writer(ports, agents);
    std::size_t const size = writer.Write(1, agents, pointers.data());
    Check(size > 0, "the world is written as a frame");
    view.Receive(writer.Data(), size);
    Recording const drawn = view.Render();
    Check(drawn.shapes >= 3 && !Wrote(drawn, "waiting"), "the view draws the world of a frame");
    Check(drawn.inside, "what the view draws is placed in the window");
    Check(!drawn.texts.empty(), "the view writes what is going on (a score, a status)");
}

void CheckProject(std::filesystem::path const& project, std::string const& environment, std::string const& visualiser)
{
    component::SetKnownModules({visualiser});
    schema::TaskSchema const task = schema::LoadTaskSchema(project / "task.json");
    Check(task.world.has_value() && task.world->size > 0, "task.json declares a world");
    if (!task.world)
    {
        return;
    }
    std::shared_ptr<environment::EnvironmentLibrary const> const library =
        environment::EnvironmentLibrary::Open(environment);
    Check(library->Info().worldSize == task.world->size,
        "the environment publishes the world of task.json (" + std::to_string(library->Info().worldSize) + " and "
            + std::to_string(task.world->size) + " values)");
    Check(library->Info().agentCapacity == task.maximumAgents, "the environment has the agents of task.json");
    if (library->Info().worldSize != task.world->size)
    {
        return;
    }
    schema::BlockGraphSchema const graphs = schema::LoadBlockGraph(project / "network.json", task);
    schema::ObserverSpec const* const observer = VisualiseurObserver(graphs);
    Check(observer != nullptr, "network.json has a Visualiseur observer (an observer with a port)");
    if (observer != nullptr)
    {
        Check(std::filesystem::equivalent(observer->component.library->Path(), visualiser),
            "the observer's library is the project's Visualiseur");
        Check(ReadsTheWholeWorld(*observer, *task.world),
            "the observer reads every world group on a port of the group's name, as a replay names them");
    }
    std::vector<float> const world = PlayWithAndWithoutWorld(library, project);
    if (!world.empty())
    {
        ViewDrawsTheWorld(visualiser, task, world);
    }
}

} // namespace

int main(int argc, char** argv)
{
    if (argc != 4)
    {
        std::cerr << "Usage: PPOKitWatchableTests <project folder> <environment library> <Visualiseur library>\n";
        return 2;
    }
    try
    {
        CheckProject(argv[1], argv[2], argv[3]);
    }
    catch (std::exception const& error)
    {
        std::cerr << "FAILED: unexpected exception: " << error.what() << '\n';
        ++failures;
    }
    if (failures != 0)
    {
        std::cerr << failures << " watchable project check(s) failed\n";
        return 1;
    }
    std::cout << "watchable project checks passed: " << argv[1] << '\n';
    return 0;
}
