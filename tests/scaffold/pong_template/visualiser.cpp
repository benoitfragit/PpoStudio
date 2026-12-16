/**
 * @file visualiser.cpp
 * @brief The pong_template Visualiseur: an observer that sends the court after each step, and the
 *        view that draws it in ppokit-viewer (live, or from a replay of `eval --replay`).
 * @details The observer is the block "watch" of network.json "observers", wired to the three
 * world groups of task.json (world.hpp). The view draws the court (left, right and top
 * walls; the bottom is open), the ball with a short trail, the paddle and the score. It
 * reads frames only: it draws a run that is training as well as a recorded evaluation.
 */
#include "world.hpp"

#include "ppokit/view/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace {

using ppokit::sdk::Call;
using ppokit::sdk::Config;
using ppokit::sdk::Manifest;
using ppokit::sdk::Shapes;
using ppokit::view::Canvas;
using ppokit::view::Frame;

/** @brief UDP port the observer sends to, the one ppokit-viewer listens on by default. */
constexpr int DefaultPort = 47000;
/** @brief Frames sent per second at most while a run trains or plays. */
constexpr double DefaultRate = 30.0;

constexpr PpokitColor Background = 0x14171CFFU;
constexpr PpokitColor CourtColor = 0x1E232BFFU;
constexpr PpokitColor WallColor = 0x8A93A3FFU;
constexpr PpokitColor BallColor = 0xF2C14EFFU;
constexpr PpokitColor TrailColor = 0xF2C14E50U;
constexpr PpokitColor PaddleColor = 0x4EA1F2FFU;
constexpr PpokitColor TextColor = 0xE6E9EFFFU;
constexpr PpokitColor MutedColor = 0x8A93A3FFU;
constexpr PpokitColor MissColor = 0xE5534BFFU;
constexpr PpokitColor SuccessColor = 0x57C785FFU;

/**
 * @brief Margins around the court, in pixels: the top one leaves room for the score, the
 *        bottom one for the paddle and the viewer's status line.
 */
constexpr float SideMargin = 24.F;
constexpr float TopMargin = 64.F;
constexpr float BottomMargin = 56.F;
constexpr float WallThickness = 4.F;
/** @brief Height of the paddle and radius of the ball, as shares of the court side. */
constexpr float PaddleHeightShare = 0.02F;
constexpr float BallRadiusShare = 0.02F;
/** @brief Past positions of the ball drawn behind it. */
constexpr std::size_t TrailLength = 12;
/** @brief A move of the ball longer than this in one frame, on an axis, is not a step: the trail starts again. */
constexpr float TrailJump = 0.15F;
constexpr float TitleSize = 22.F;
constexpr float NoteSize = 16.F;

/** @brief Sends the three world groups it is wired to. */
class PongTemplateWatch final : public ppokit::sdk::Component
{
public:
    static Manifest Describe()
    {
        Manifest manifest("pong_template_watch", 1);
        manifest.Input(pong_template_world::BallGroup, {pong_template_world::BallValues})
            .Input(pong_template_world::PaddleGroup, {pong_template_world::PaddleValues})
            .Input(pong_template_world::ScoreGroup, {pong_template_world::ScoreValues});
        manifest.Observer();
        manifest.Integer("port", DefaultPort, 1024, 65535).Number("rate", DefaultRate, 1.0, 240.0);
        return manifest;
    }

    PongTemplateWatch(Config const& config, Shapes const& /*shapes*/, std::uint64_t /*seed*/)
        : sender_(config, {{pong_template_world::BallGroup, pong_template_world::BallValues},
                              {pong_template_world::PaddleGroup, pong_template_world::PaddleValues},
                              {pong_template_world::ScoreGroup, pong_template_world::ScoreValues}})
    {
    }

    void Forward(Call const& call) override { sender_.Send(call); }

private:
    ppokit::view::FrameSender sender_;
};

/** @brief A point of the court, in pixels. */
struct Pixel final
{
    float x = 0.F;
    float y = 0.F;
};

/** @brief The square of the window the court is drawn in. */
struct CourtArea final
{
    float left = 0.F;
    float top = 0.F;
    float side = 0.F;

    /** @brief A point of the court (unit square, y upwards) in pixels (y downwards). */
    Pixel At(float x, float y) const noexcept { return {left + x * side, top + (1.F - y) * side}; }
};

/**
 * @brief The largest square below the score line, on the left of the window: the right side
 *        stays free for the viewer's Decision X-ray panel.
 */
CourtArea FitCourt(Canvas const& canvas) noexcept
{
    float const side =
        std::max(1.F, std::min(canvas.Width() - 2.F * SideMargin, canvas.Height() - TopMargin - BottomMargin));
    return {SideMargin, TopMargin, side};
}

/** @brief Draws the court of the last frame received. */
class PongTemplateView final
{
public:
    static char const* Name() { return "pong_template"; }

    explicit PongTemplateView(std::string const& /*configJson*/) {}

    void Receive(Frame const& frame)
    {
        Frame::Port const* const ball = frame.Find(pong_template_world::BallGroup);
        Frame::Port const* const score = frame.Find(pong_template_world::ScoreGroup);
        if (ball != nullptr && ball->values.size() >= pong_template_world::BallValues)
        {
            bool const newEpisode = score != nullptr && score->values.size() >= pong_template_world::ScoreValues
                && score->values[pong_template_world::Hits] < lastHits_;
            if (newEpisode)
            {
                trailCount_ = 0;
            }
            RememberBall(ball->values[pong_template_world::BallX], ball->values[pong_template_world::BallY]);
        }
        if (score != nullptr && score->values.size() >= pong_template_world::ScoreValues)
        {
            lastHits_ = score->values[pong_template_world::Hits];
        }
        frame_ = frame;
    }

    void Input(PpokitViewInput const& /*input*/) {}

    void Render(Canvas const& canvas)
    {
        canvas.Clear(Background);
        CourtArea const court = FitCourt(canvas);
        DrawCourt(canvas, court);
        Frame::Port const* const ball = frame_.Find(pong_template_world::BallGroup);
        Frame::Port const* const paddle = frame_.Find(pong_template_world::PaddleGroup);
        Frame::Port const* const score = frame_.Find(pong_template_world::ScoreGroup);
        if (ball == nullptr || paddle == nullptr || ball->values.size() < pong_template_world::BallValues
            || paddle->values.size() < pong_template_world::PaddleValues)
        {
            canvas.Text("pong_template: waiting for a frame", SideMargin, SideMargin, TitleSize, TextColor);
            return;
        }
        DrawTrail(canvas, court);
        DrawPaddle(canvas, court, paddle->values[pong_template_world::PaddleX], paddle->values[pong_template_world::PaddleHalfWidth]);
        Pixel const centre = court.At(ball->values[pong_template_world::BallX], ball->values[pong_template_world::BallY]);
        canvas.Circle(centre.x, centre.y, BallRadiusShare * court.side, true, BallColor);
        if (score != nullptr && score->values.size() >= pong_template_world::ScoreValues)
        {
            DrawScore(canvas, *score);
        }
    }

private:
    /** @brief Adds a place of the ball; a jump (another episode, another replay) starts the trail again. */
    void RememberBall(float x, float y) noexcept
    {
        Pixel const& last = trail_[(trailNext_ + TrailLength - 1) % TrailLength];
        if (trailCount_ > 0 && (std::abs(x - last.x) > TrailJump || std::abs(y - last.y) > TrailJump))
        {
            trailCount_ = 0;
        }
        trail_[trailNext_] = {x, y};
        trailNext_ = (trailNext_ + 1) % TrailLength;
        trailCount_ = std::min(trailCount_ + 1, TrailLength);
    }

    /** @brief The floor of the court and its three walls; the bottom edge is open. */
    static void DrawCourt(Canvas const& canvas, CourtArea const& court)
    {
        canvas.Rectangle(court.left, court.top, court.side, court.side, true, CourtColor);
        Pixel const topLeft = court.At(0.F, 1.F);
        Pixel const topRight = court.At(1.F, 1.F);
        Pixel const bottomLeft = court.At(0.F, 0.F);
        Pixel const bottomRight = court.At(1.F, 0.F);
        canvas.Line(topLeft.x, topLeft.y, topRight.x, topRight.y, WallThickness, WallColor);
        canvas.Line(topLeft.x, topLeft.y, bottomLeft.x, bottomLeft.y, WallThickness, WallColor);
        canvas.Line(topRight.x, topRight.y, bottomRight.x, bottomRight.y, WallThickness, WallColor);
    }

    /** @brief The past positions of the ball, the oldest the smallest. */
    void DrawTrail(Canvas const& canvas, CourtArea const& court) const
    {
        for (std::size_t age = 1; age < trailCount_; ++age)
        {
            Pixel const& past = trail_[(trailNext_ + TrailLength - 1 - age) % TrailLength];
            Pixel const at = court.At(past.x, past.y);
            float const share = 1.F - static_cast<float>(age) / static_cast<float>(TrailLength);
            canvas.Circle(at.x, at.y, BallRadiusShare * court.side * share, true, TrailColor);
        }
    }

    static void DrawPaddle(Canvas const& canvas, CourtArea const& court, float x, float halfWidth)
    {
        Pixel const left = court.At(x - halfWidth, 0.F);
        float const height = PaddleHeightShare * court.side;
        canvas.Rectangle(left.x, left.y, 2.F * halfWidth * court.side, height, true, PaddleColor);
    }

    /** @brief "returns 3 / 5" above the court, and what the last step decided. */
    static void DrawScore(Canvas const& canvas, Frame::Port const& score)
    {
        int const hits = static_cast<int>(score.values[pong_template_world::Hits]);
        int const goal = static_cast<int>(score.values[pong_template_world::GoalHits]);
        canvas.Text("returns " + std::to_string(hits) + " / " + std::to_string(goal), SideMargin, SideMargin * 0.5F,
            TitleSize, TextColor);
        float const noteY = SideMargin * 0.5F + TitleSize + 4.F;
        if (score.values[pong_template_world::Missed] > 0.5F)
        {
            canvas.Text("ball missed: the episode fails", SideMargin, noteY, NoteSize, MissColor);
        }
        else if (goal > 0 && hits >= goal)
        {
            canvas.Text("success: enough returns", SideMargin, noteY, NoteSize, SuccessColor);
        }
        else
        {
            canvas.Text("the paddle must return the ball", SideMargin, noteY, NoteSize, MutedColor);
        }
    }

    Frame frame_;
    /** @brief Past positions of the ball, in court units; a ring written at trailNext_. */
    std::array<Pixel, TrailLength> trail_{};
    std::size_t trailNext_ = 0;
    std::size_t trailCount_ = 0;
    float lastHits_ = 0.F;
};

} // namespace

PPOKIT_COMPONENTS(PongTemplateWatch)
PPOKIT_VIEWS(PongTemplateView)
