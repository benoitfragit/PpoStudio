// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file viewer/xray_panel.hpp
 * @brief The decision X-ray panel of ppokit-viewer: what an agent saw, the distribution it
 *        had, the action it took, the critic's value and the rewards of one replayed step.
 * @details Two layers. BuildXrayPanel is pure: from an X-ray file in memory
 * (ppokit/view/xray.hpp) and a place (episode, step, agent) it computes the rows and curves
 * to show, with no window and no graphics library, so it is tested headless
 * (viewer/xray_panel.cpp). DrawXrayPanel and XrayOverlay draw that model with raylib
 * primitives in a column on the right of the window (viewer/xray_panel_draw.cpp).
 */
#pragma once

#include "ppokit/view/xray.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::viewer {

/** @brief How the bar of a row is drawn. */
enum class XrayBar : std::uint8_t
{
    /** @brief No bar: the value is a text. */
    None,
    /** @brief From the left, `fraction` in [0, 1] (a probability). */
    Share,
    /** @brief From the middle, `fraction` in [-1, 1] (a signed value against the scale of its section). */
    Signed,
};

/** @brief One line of the panel: a label, a value in words and its bar. */
struct XrayPanelRow final
{
    std::string label;
    std::string value;
    XrayBar bar = XrayBar::None;
    /** @brief Length of the bar, in [0, 1] (Share) or [-1, 1] (Signed). */
    float fraction = 0.F;
    /** @brief True for what the agent chose (the category taken). */
    bool chosen = false;
};

/** @brief A titled block of rows: an observation group, the distribution, the rewards... */
struct XrayPanelSection final
{
    std::string title;
    std::vector<XrayPanelRow> rows;
};

/** @brief One curve over the frames of the episode. */
struct XrayPanelCurve final
{
    std::string name;
    /** @brief One point per frame it covers, from frame 0. */
    std::vector<float> points;
};

/** @brief Everything the panel shows for one agent at one frame. */
struct XrayPanelModel final
{
    /** @brief Episodes and agents count from 1. For single-agent decisions with shift indices,
     * the zero-based file record replaces the agent label and counts earlier terminal records.
     */
    std::string title;
    /** @brief Lines under the title: verification, missing value, limits, absent agent. */
    std::vector<std::string> notes;
    /** @brief False when the agent row is absent at this frame. */
    bool available = false;
    /** @brief True on the last frame of the episode: a state without decision. */
    bool terminal = false;
    std::vector<XrayPanelSection> sections;
    /** @brief "V", "return-to-go" and "advantage" of the agent over the episode (those the file allows). */
    std::vector<XrayPanelCurve> curves;
    /** @brief Frame of the episode the model was built for: where the cursor is on the curves. */
    std::size_t cursor = 0;
};

/** @brief Titles of the fixed sections, also what the tests look for. */
inline constexpr char XrayDistributionTitle[] = "distribution";
inline constexpr char XrayActionTitle[] = "action taken";
inline constexpr char XrayValueTitle[] = "critic";
inline constexpr char XrayRewardTitle[] = "reward";
inline constexpr char XrayObservationPrefix[] = "observation.";
inline constexpr char XrayCriticPrefix[] = "critic input.";
inline constexpr char XrayValueCurve[] = "V";
inline constexpr char XrayReturnCurve[] = "return-to-go";
inline constexpr char XrayAdvantageCurve[] = "advantage";

/**
 * @brief Index, in `xray.episodes`, of the episode a replay frame names.
 * @param episode Episode number of the frame (ReplayFrame::episode).
 * @return Nothing when the X-ray did not record that episode.
 */
std::optional<std::size_t> FindXrayEpisode(view::Xray const& xray, std::uint32_t episode);

/**
 * @brief Computes what the panel shows.
 * @param episode Index in `xray.episodes`.
 * @param step Frame of the episode: 0 .. its steps (the last one is the terminal state).
 * @param agent Agent row, below the header's agent capacity.
 * @return The model; pure, the file is not modified.
 * @throws std::out_of_range for an episode, a step or an agent the file does not have.
 */
XrayPanelModel BuildXrayPanel(view::Xray const& xray, std::size_t episode, std::size_t step, std::size_t agent);

/** @brief Width of the panel column in logical units. */
inline constexpr float XrayPanelWidth = 380.F;

/**
 * @brief Draws a model with raylib primitives in the rectangle (x, y, width, height), between
 *        BeginDrawing and EndDrawing. A value is drawn whole, its bar made shorter when it needs
 *        the room. Rows that do not fit above the curves are left out, and a last line says
 *        how many ("... 6 more rows").
 */
void DrawXrayPanel(XrayPanelModel const& model, float x, float y, float width, float height,
    XrayPanelSection const* shift = nullptr);

/**
 * @brief The panel as the viewer uses it during a replay: the file, whether it is shown, and
 *        the agent looked at. X toggles the panel, Tab goes to the next agent.
 */
class XrayOverlay final
{
public:
    /**
     * @param file X-ray file (--xray); empty to look for the one beside the replay
     *        (view::XrayPathFor), which may not exist: the overlay then stays empty.
     * @param replay The replay file being played.
     * @throws std::runtime_error when a file named by --xray, or found beside the replay,
     *         cannot be read (the reason of view::ReadXray).
     */
    XrayOverlay(std::string const& file, std::string const& replay);

    /**
     * @brief Goes to another replay (the viewer switched snapshot): shows the X-ray file beside
     *        it when there is one, nothing otherwise. The panel stays shown or hidden as it was.
     * @param replay The replay file now played.
     * @throws std::runtime_error when the file beside the replay cannot be read (the reason of
     *         view::ReadXray); the overlay is then empty.
     */
    void Switch(std::string const& replay);

    /** @brief True when an X-ray file was read. */
    bool Loaded() const noexcept { return xray_.has_value(); }
    /** @brief Agents the X-ray records (Tab goes through them); 0 without a file. */
    std::size_t Agents() const noexcept { return xray_ ? xray_->layout.agents : 0; }
    /** @brief Applies the X and Tab keys pressed since the previous frame. */
    void ReadKeys() noexcept;
    /** @brief Draws the panel for the replay frame shown, when it is visible. */
    void Draw(float width, float height, std::uint32_t episode, std::uint32_t step,
        XrayPanelSection const* shift = nullptr);
    /** @brief The shift controller is bound to this single replay for its entire lifetime. */
    view::Xray const& Recording() const { return xray_.value(); }
    bool Visible() const noexcept { return visible_; }

private:
    std::optional<view::Xray> xray_;
    bool visible_ = false;
    std::size_t agent_ = 0;
    /** @brief The model drawn last and what it was built for. */
    XrayPanelModel model_;
    std::uint32_t modelEpisode_ = 0;
    std::uint32_t modelStep_ = 0;
    std::size_t modelAgent_ = 0;
    bool modelValid_ = false;
};

} // namespace ppokit::viewer
