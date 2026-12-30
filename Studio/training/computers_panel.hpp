// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/computers_panel.hpp
 * @brief "Computers" of the launch settings: the computers that share the work, and the window that adds one.
 * @details Alone, it is one line: "This computer", and the button that adds another. With others, one row each opens
 * under the line. The program that watches them runs only while these rows or that window are shown.
 */
#pragma once

#include "ppokit/editor/computers_session.hpp"

#include <imgui.h>

#include <array>
#include <filesystem>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ppokit::studio {

/** @brief What the panel needs to know of the project it is shown for. */
struct ComputersContext final
{
    std::filesystem::path project;
    /** @brief The files of the project the estimate depends on, as they are now: another text makes it asked again. */
    std::string projectState;
    /** @brief False while a program of the project runs: nothing is measured beside it. */
    bool idle = true;
    /** @brief The project trains with PPO or MAPPO without `"random": "per_environment"`: the panel offers to add it. */
    bool lacksRandomKey = false;
    /** @brief The computers that help a training of this project now, by their identities. */
    std::vector<std::string> helping;
};

/** @brief Color of a dot: green, orange, red, or grey while nothing is known. */
ImVec4 ComputerDotColor(editor::ComputerDot dot) noexcept;

class ComputersPanel final
{
public:
    explicit ComputersPanel(std::filesystem::path listFile = editor::ComputersSession::DefaultListFile()) : session_(std::move(listFile)) {}

    editor::ComputersSession& Session() noexcept { return session_; }
    /** @brief Takes the answers of the programs, and ends the watching once the panel is no longer drawn. To call at every frame, before Draw. */
    void Poll();
    /**
     * @brief Draws the line and what is open under it; nothing with a ppokit-run that has no `computers` command.
     * @return True when the user agrees to add `"random": "per_environment"` to training.json.
     */
    bool Draw(ComputersContext const& context);
    /** @brief What the other computers bring, for the tooltip of Train; empty while it is not known. */
    std::string Promise();

    /** @brief Middles of what was drawn last, in screen coordinates; (0, 0) for what was not. */
    struct Hotspots final
    {
        ImVec2 add{};
        ImVec2 fold{};
        ImVec2 randomKey{};
        ImVec2 confirmAdd{};
        ImVec2 notShown{};
        /** @brief Of the first computer. */
        ImVec2 use{};
        ImVec2 details{};
        ImVec2 remove{};
        ImVec2 confirmRemove{};
    };
    Hotspots const& Spots() const noexcept { return hotspots_; }

private:
    void TakeAnswers();
    /** @brief The rows of the computers and the sentence under them. */
    bool DrawOpened(ComputersContext const& context, std::vector<editor::Computer> const& others);
    void DrawRows(ComputersContext const& context, std::vector<editor::Computer> const& others);
    /** @param helpsHere What keeps this computer busy is this project. */
    void DrawRow(editor::Computer const& computer, std::size_t position, bool helpsHere);
    /** @brief Measures again when a computer the estimate does not count comes back. */
    void NoticeReturns(std::vector<editor::Computer> const& others);
    void DrawDetails(editor::Computer const& computer);
    void DrawThreads(editor::Computer const& computer);
    void DrawRemoval(editor::Computer const& computer);
    /** @brief The part of the work of a computer, by its identity: empty for this one. */
    std::string PartOf(std::string const& id) const;
    bool DrawPromise(ComputersContext const& context, std::vector<editor::Computer> const& others);
    void DrawAddWindow();
    void DrawFound();
    void DrawNotShown();
    void AskToAdd();

    editor::ComputersSession session_;
    Hotspots hotspots_;
    /** @brief The rows, or the window that adds a computer, were drawn since the last Poll. */
    bool watching_ = false;
    /** @brief Whether the rows are shown, once the user chose; before, they are when there is another computer. */
    std::optional<bool> shown_;
    /** @brief The computer whose details are open; empty: none. */
    std::string opened_;
    std::array<char, 128> name_{};
    int threads_ = 0;
    bool removing_ = false;
    /** @brief What the last test measured; what went wrong with the last change. */
    std::string measure_;
    std::string problem_;

    std::array<char, 96> code_{};
    bool codeFocus_ = false;
    bool notShown_ = false;
    bool added_ = false;
    std::string addProblem_;
    /** @brief The computers an estimate counts: those that answered since the studio is open. */
    std::vector<std::string> counted_;
    /** @brief The computers that did not answer when last seen. */
    std::vector<std::string> away_;
    /** @brief How many times something the project does not show asked for another estimate. */
    int estimateRound_ = 0;
};

} // namespace ppokit::studio
