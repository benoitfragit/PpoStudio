// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file tests/xray_panel_tests.cpp
 * @brief The model of the viewer's decision X-ray panel (viewer/xray_panel.cpp), without a
 *        window: rows of the observation, distribution, action, value and rewards, and the
 *        curves with their cursor, on a small file written for the test.
 */
#include "xray_panel.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace ppokit;

constexpr double Tolerance = 1e-6;

int failures = 0;

void Check(bool condition, std::string const& description)
{
    if (!condition)
    {
        std::cerr << "FAILED: " << description << '\n';
        ++failures;
    }
}

bool Near(double left, double right)
{
    return std::abs(left - right) < Tolerance;
}

std::filesystem::path Folder()
{
    std::filesystem::path const folder = std::filesystem::temp_directory_path() / "ppokit_xray_panel_tests";
    std::filesystem::create_directories(folder);
    return folder;
}

/** @brief Two agent rows; a Gaussian, a Bernoulli and a three-way categorical action. */
view::XrayHeader PanelHeader(bool hasValue)
{
    view::XrayHeader header;
    header.policySha256 = "abcd";
    header.hasValue = hasValue;
    header.gamma = 0.5;
    header.lambda = 0.5;
    header.agentCapacity = 2;
    header.observationGroups = {{"target", 0, 2, 1, {"dx", "dy"}}, {"tracks", 2, 2, 2, {}}};
    header.action = {"vx", "fire", "mode"};
    header.heads.gaussianAxes = {0};
    header.heads.bernoulliAxes = {1};
    header.heads.categorical = {{2, 3, std::nullopt}};
    header.rewardChannels = {"Progress", "Goal"};
    header.criticGroups = {{"own", 0, 2, 1, {}}};
    header.hasCriticInput = true;
    return header;
}

/** @brief The row of agent 0 at `step`: reward step + 1, value (step + 1) / 2; agent 1 is absent. */
std::vector<float> PanelRows(view::XrayLayout const& layout, std::size_t step)
{
    std::vector<float> rows(layout.RecordFloats(), 0.F);
    rows[view::XrayLayout::Available] = 1.F;
    float const observation[6] = {0.5F, -2.F, 0.25F, 0.F, -0.25F, 1.F};
    std::copy(observation, observation + 6, rows.begin() + view::XrayLayout::Observation);
    rows[layout.Action()] = 0.5F;
    rows[layout.Action() + 1] = 1.F;
    rows[layout.Action() + 2] = 1.F;
    rows[layout.GaussianMean()] = 0.5F;
    rows[layout.GaussianLogStd()] = std::log(0.25F);
    rows[layout.BernoulliLogit()] = 0.F;
    rows[layout.CategoricalLogit() + 1] = std::log(2.F);
    rows[layout.Value()] = 0.5F * static_cast<float>(step + 1);
    rows[layout.Reward()] = static_cast<float>(step + 1);
    rows[layout.Channels()] = static_cast<float>(step + 1) + 1.F;
    rows[layout.Channels() + 1] = -1.F;
    rows[layout.CriticInput()] = 0.75F;
    return rows;
}

/** @brief One episode (number 4) of three steps that ends, then its terminal record. */
view::Xray PanelFile(bool hasValue)
{
    std::filesystem::path const file = Folder() / (hasValue ? "valued.xray" : "plain.xray");
    {
        view::XrayWriter writer(file, PanelHeader(hasValue));
        for (std::uint32_t step = 0; step < 3; ++step)
        {
            std::vector<float> const rows = PanelRows(writer.Layout(), step);
            (void)writer.Write(4, step, step == 2 ? PPOKIT_STEP_TERMINATED : PPOKIT_STEP_RUNNING, false, rows.data());
        }
        std::vector<float> const last(writer.Layout().RecordFloats(), 0.F);
        (void)writer.Write(4, 3, PPOKIT_STEP_TERMINATED, true, last.data());
        (void)writer.Finish(true);
    }
    return view::ReadXray(file);
}

viewer::XrayPanelSection const* Find(viewer::XrayPanelModel const& model, std::string const& title)
{
    for (viewer::XrayPanelSection const& section : model.sections)
    {
        if (section.title == title)
        {
            return &section;
        }
    }
    return nullptr;
}

viewer::XrayPanelCurve const* FindCurve(viewer::XrayPanelModel const& model, std::string const& name)
{
    for (viewer::XrayPanelCurve const& curve : model.curves)
    {
        if (curve.name == name)
        {
            return &curve;
        }
    }
    return nullptr;
}

void DecisionOfAnAgent()
{
    view::Xray const xray = PanelFile(true);
    Check(viewer::FindXrayEpisode(xray, 4) == std::size_t{0} && !viewer::FindXrayEpisode(xray, 0),
        "the episode of a replay frame is found by its number");
    viewer::XrayPanelModel const model = viewer::BuildXrayPanel(xray, 0, 1, 0);
    Check(model.title == "episode 5  step 1  agent 1 of 2" && model.available && !model.terminal && model.cursor == 1,
        "panel: the title names the frame as the replay status line does, agents counted from 1 as the views label them: " + model.title);
    Check(model.notes.size() >= 2 && model.notes[0] == "verified: shadow action = action taken"
            && model.notes[1] == "Replay / trace pairing not verified",
        "panel: shadow action agreement does not verify the replay/trace pairing");

    viewer::XrayPanelSection const* const distribution = Find(model, viewer::XrayDistributionTitle);
    Check(distribution != nullptr && distribution->rows.size() == 5, "panel: one row per Gaussian, Bernoulli and category");
    if (distribution != nullptr && distribution->rows.size() == 5)
    {
        std::vector<viewer::XrayPanelRow> const& rows = distribution->rows;
        Check(rows[0].label == "vx" && rows[0].value == "+0.5 +/- 0.25" && rows[0].bar == viewer::XrayBar::Signed
                && Near(rows[0].fraction, 0.5),
            "panel: a Gaussian component shows its mean and standard deviation");
        Check(rows[1].label == "P(fire)" && rows[1].value == "50.0 %" && rows[1].bar == viewer::XrayBar::Share
                && Near(rows[1].fraction, 0.5) && rows[1].chosen,
            "panel: a Bernoulli component shows its probability and the decision taken");
        Check(rows[2].label == "mode = 0" && Near(rows[2].fraction, 0.25) && Near(rows[3].fraction, 0.5)
                && Near(rows[4].fraction, 0.25) && rows[3].value == "50.0 %",
            "panel: a categorical component shows the probability of each category");
        Check(Near(rows[2].fraction + rows[3].fraction + rows[4].fraction, 1.0), "panel: the probabilities sum to 1");
        Check(!rows[2].chosen && rows[3].chosen && !rows[4].chosen, "panel: the category taken is marked");
    }

    viewer::XrayPanelSection const* const action = Find(model, viewer::XrayActionTitle);
    Check(action != nullptr && action->rows.size() == 3 && action->rows[0].label == "vx"
            && action->rows[0].value == "+0.5" && action->rows[2].value == "+1  logit gap 0.693",
        "panel: the action taken, component by component");
    viewer::XrayPanelSection const* const value = Find(model, viewer::XrayValueTitle);
    Check(value != nullptr && value->rows.size() == 1 && value->rows[0].value == "+1"
            && value->rows[0].bar == viewer::XrayBar::None,
        "panel: the critic's value of the state");

    viewer::XrayPanelSection const* const reward = Find(model, viewer::XrayRewardTitle);
    Check(reward != nullptr && reward->rows.size() == 3 && reward->rows[0].label == "total"
            && reward->rows[0].value == "+2" && reward->rows[1].label == "Progress" && reward->rows[2].label == "Goal",
        "panel: the reward of the step and each channel by name");
    if (reward != nullptr && reward->rows.size() == 3)
    {
        // One scale for the three: the largest magnitude is the Progress channel, 3.
        Check(Near(reward->rows[0].fraction, 2.0 / 3.0) && Near(reward->rows[1].fraction, 1.0)
                && Near(reward->rows[2].fraction, -1.0 / 3.0),
            "panel: reward bars share one scale and keep their sign");
    }

    viewer::XrayPanelSection const* const target = Find(model, "observation.target");
    viewer::XrayPanelSection const* const tracks = Find(model, "observation.tracks");
    Check(target != nullptr && target->rows.size() == 2 && target->rows[0].label == "dx"
            && target->rows[1].label == "dy" && target->rows[1].value == "-2"
            && Near(target->rows[0].fraction, 0.25) && Near(target->rows[1].fraction, -1.0),
        "panel: an observation group shows its named features against the group's scale");
    Check(tracks != nullptr && tracks->rows.size() == 4 && tracks->rows[0].label == "0.[0]"
            && tracks->rows[3].label == "1.[1]" && Near(tracks->rows[2].fraction, -0.25),
        "panel: a set shows each element, values within [-1, 1] keep their size");
    viewer::XrayPanelSection const* const critic = Find(model, "critic input.own");
    Check(critic != nullptr && critic->rows.size() == 2 && critic->rows[0].value == "+0.75",
        "panel: the centralized critic input, group by group");
}

void CategoricalLogitGap()
{
    auto xray = PanelFile(false);
    xray.header.heads.categorical.front().maskOffset = 0;
    float* const row = xray.records.front().rows.data();
    float* const mask = row + view::XrayLayout::Observation;
    float* const logits = row + xray.layout.CategoricalLogit();
    auto const actionText = [&]() {
        auto const model = viewer::BuildXrayPanel(xray, 0, 0, 0);
        auto const* action = Find(model, viewer::XrayActionTitle);
        return action ? action->rows.at(2).value : std::string{};
    };
    mask[0] = 0.5F;
    mask[1] = mask[2] = 1.F;
    logits[0] = 2000.F;
    logits[1] = 1000.F;
    logits[2] = 100.F;
    Check(actionText() == "+1  logit gap 900",
        "gap: ignore a forbidden higher score and use logits even when probabilities saturate");
    logits[2] = 1000.F;
    Check(actionText() == "+1  logit gap 0", "gap: another eligible category ties the chosen one");
    logits[2] = 1001.F;
    Check(actionText() == "+1", "gap: omit a non-maximal choice");
    logits[2] = std::numeric_limits<float>::infinity();
    Check(actionText() == "+1", "gap: omit non-finite eligible scores");
    logits[2] = 998.F;
    mask[2] = 0.F;
    Check(actionText() == "+1", "gap: no eligible alternative");
    mask[2] = mask[0] = 1.F;
    logits[0] = 999.F;
    mask[1] = 0.F;
    Check(actionText() == "+1", "gap: the recorded choice is forbidden");
    mask[1] = 1.F;
    Check(actionText() == "+1  logit gap 1", "gap: choose the nearest eligible rival");
    xray.header.verified = false;
    Check(actionText() == "+1", "gap: omit an unverified distribution");
}

void ShiftIndices()
{
    view::Xray xray;
    xray.header.verified = true;
    xray.header.update = 0;
    xray.header.policySha256 = std::string(64, 'a');
    xray.header.action = {"move"};
    xray.header.heads.categorical = {{0, 3, std::nullopt}};
    xray.header.observationGroups = {{"ball", 0, 2, 1, {"x", "y"}}, {"paddle", 2, 1, 1, {"position"}}};
    xray.layout = view::XrayLayoutOf(xray.header);
    std::vector<float> rows(xray.layout.RecordFloats(), 0.F);
    rows[view::XrayLayout::Available] = 1.F;
    xray.episodes = {{0, 0, 2}, {1, 2, 3}};
    xray.records = {{0, 0, PPOKIT_STEP_TERMINATED, false, rows}, {0, 1, PPOKIT_STEP_TERMINATED, true, rows},
        {1, 0, PPOKIT_STEP_RUNNING, false, rows}, {1, 1, PPOKIT_STEP_TERMINATED, false, rows},
        {1, 2, PPOKIT_STEP_TERMINATED, true, rows}};
    auto const model = viewer::BuildXrayPanel(xray, 1, 1, 0);
    auto const* ball = Find(model, "observation.ball");
    auto const* paddle = Find(model, "observation.paddle");
    Check(model.title == "episode 2  step 1  record 3" && ball && paddle
            && ball->rows.at(0).label == "[0] x" && ball->rows.at(1).label == "[1] y"
            && paddle->rows.at(0).label == "[2] position",
        "shift: the record counts earlier terminal frames and coordinates span observation groups");

    auto const unchanged = [&](std::size_t step) {
        auto const panel = viewer::BuildXrayPanel(xray, 1, step, 0);
        auto const* group = Find(panel, "observation.paddle");
        return panel.title.find("agent 1 of 1") != std::string::npos && group && group->rows.at(0).label == "position";
    };
    Check(unchanged(2), "shift: no indices for a terminal frame");
    xray.records[2].rows[view::XrayLayout::Available] = 0.F;
    Check(unchanged(0), "shift: no indices for an absent agent");
    xray.records[2].rows[view::XrayLayout::Available] = 0.5F;
    Check(unchanged(0), "shift: no indices for a malformed availability flag");
    xray.header.update.reset();
    Check(unchanged(1), "shift: no indices without a recorded update");
    xray.header.update = 0;
    xray.header.policySha256.clear();
    Check(unchanged(1), "shift: no indices without a policy hash");
    xray.header.policySha256 = std::string(64, 'a');
    xray.header.verified = false;
    Check(unchanged(1), "shift: no indices for an unverified shadow");
    auto const unverified = viewer::BuildXrayPanel(xray, 1, 1, 0);
    Check(unverified.notes.size() >= 2 && unverified.notes[0] == "NOT verified: distributions may be off"
            && unverified.notes[1] == "Replay / trace pairing not verified",
        "panel: pairing is also unverified when action agreement failed");
    xray.header.verified = true;
    xray.header.recurrent = true;
    Check(unchanged(1), "shift: no indices for a recurrent model");
    xray.header.recurrent = false;
    xray.header.heads.categorical.front().maskOffset = 0;
    Check(unchanged(1), "shift: no indices for a masked head");
}

void CurvesAndCursor()
{
    view::Xray const xray = PanelFile(true);
    viewer::XrayPanelModel const model = viewer::BuildXrayPanel(xray, 0, 2, 0);
    viewer::XrayPanelCurve const* const value = FindCurve(model, viewer::XrayValueCurve);
    viewer::XrayPanelCurve const* const returns = FindCurve(model, viewer::XrayReturnCurve);
    viewer::XrayPanelCurve const* const advantage = FindCurve(model, viewer::XrayAdvantageCurve);
    // Rewards 1, 2, 3 and values 0.5, 1, 1.5 with gamma = lambda = 0.5, as tests/xray_tests.cpp.
    Check(value != nullptr && value->points == std::vector<float>({0.5F, 1.F, 1.5F, 0.F}),
        "curves: V of each frame, and no future after an episode that ended");
    Check(returns != nullptr && returns->points == std::vector<float>({2.75F, 3.5F, 3.F, 0.F}),
        "curves: the return-to-go of each frame");
    Check(advantage != nullptr && advantage->points == std::vector<float>({1.53125F, 2.125F, 1.5F}),
        "curves: the advantage of each step");
    Check(model.cursor == 2 && model.curves.size() == 3, "curves: the cursor is the frame shown");
}

void StatesWithoutDecision()
{
    view::Xray const xray = PanelFile(true);
    viewer::XrayPanelModel const terminal = viewer::BuildXrayPanel(xray, 0, 3, 0);
    Check(terminal.terminal && Find(terminal, viewer::XrayDistributionTitle) == nullptr
            && Find(terminal, viewer::XrayRewardTitle) == nullptr && Find(terminal, "observation.target") != nullptr
            && terminal.cursor == 3 && terminal.notes.back().find("no decision") != std::string::npos,
        "panel: the last frame of an episode shows a state, no decision");
    viewer::XrayPanelModel const absent = viewer::BuildXrayPanel(xray, 0, 0, 1);
    Check(!absent.available && Find(absent, viewer::XrayDistributionTitle) == nullptr
            && Find(absent, viewer::XrayActionTitle) == nullptr
            && absent.notes.back().find("absent") != std::string::npos,
        "panel: an absent agent has no distribution and the panel says why");
    bool refused = false;
    try
    {
        (void)viewer::BuildXrayPanel(xray, 0, 4, 0);
    }
    catch (std::out_of_range const&)
    {
        refused = true;
    }
    Check(refused, "panel: a frame the file does not have is refused");
}

void FileWithoutValue()
{
    view::Xray const xray = PanelFile(false);
    viewer::XrayPanelModel const model = viewer::BuildXrayPanel(xray, 0, 0, 0);
    Check(Find(model, viewer::XrayValueTitle) == nullptr && FindCurve(model, viewer::XrayValueCurve) == nullptr
            && FindCurve(model, viewer::XrayAdvantageCurve) == nullptr
            && FindCurve(model, viewer::XrayReturnCurve) != nullptr && model.curves.size() == 1,
        "panel: without value, only the return-to-go is drawn");
    bool told = false;
    for (std::string const& note : model.notes)
    {
        told = told || note.find("no value") != std::string::npos;
    }
    Check(told, "panel: a file without value says so");
}

/** @brief An X-ray that cannot be read does not prevent the replay beside it, unless it was asked by name (--xray). */
void DamagedFileBesideAReplay()
{
    (void)PanelFile(true);
    std::filesystem::path const cut = Folder() / "cut.xray";
    std::filesystem::copy_file(Folder() / "valued.xray", cut, std::filesystem::copy_options::overwrite_existing);
    std::filesystem::resize_file(cut, std::filesystem::file_size(cut) - 1);
    std::string const whole = (Folder() / "valued.ppkr").string();
    std::string const damaged = (Folder() / "cut.ppkr").string();
    auto const opens = [](std::string const& file, std::string const& replay) {
        try
        {
            viewer::XrayOverlay const overlay(file, replay);
            return true;
        }
        catch (std::runtime_error const&)
        {
            return false;
        }
    };
    Check(!opens(cut.string(), damaged), "overlay: a damaged file named on the command line is an error");
    Check(opens({}, damaged), "overlay: a damaged file found beside the replay is not");
    viewer::XrayOverlay overlay({}, whole);
    bool const before = overlay.Loaded();
    overlay.Switch(damaged);
    bool const during = overlay.Loaded();
    overlay.Switch(whole);
    Check(before && !during && overlay.Loaded(), "overlay: only the replay beside the damaged file has no panel");
}

} // namespace

int main()
{
    DecisionOfAnAgent();
    CategoricalLogitGap();
    ShiftIndices();
    CurvesAndCursor();
    StatesWithoutDecision();
    FileWithoutValue();
    DamagedFileBesideAReplay();
    std::filesystem::remove_all(Folder());
    if (failures != 0)
    {
        std::cerr << failures << " check(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "PPOKit X-ray panel tests passed\n";
    return EXIT_SUCCESS;
}
