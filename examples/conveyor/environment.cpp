// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "conveyor_layout.hpp"
#include "parts.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <random>

using Layout = conveyor::TaskLayout;
using ppokit::runtime::StepEnd;

class Conveyor final
{
public:
    static constexpr std::size_t MetricCount = 6;

    // No state is shared between two games: ppokit-run may step them on several threads.
    static constexpr bool ParallelInstances = true;

    Conveyor(std::filesystem::path const& /*project*/, std::uint64_t seed)
        : random_(static_cast<std::uint32_t>(seed)), weights_(Layout::Reward::DefaultWeights)
    {
    }

    void Reset(float* observation, float* world)
    {
        speed_ = Uniform(3.5F, 5.0F);
        travelled_ = 0.0F;
        steps_ = 0;
        next_ = 0;
        gate_ = 0;
        outcome_ = 0;
        choice_ = 0;
        truth_ = 0;
        sinceDrop_ = 0;
        inBin_.fill(0);
        sorted_.fill(0);

        NewParts();
        NewLook();
        // The pictures of the steps before the first one: the belt was already running.
        for (int past = History - 1; past >= 0; --past)
        {
            Camera(travelled_ - static_cast<float>(past) * speed_, history_[static_cast<std::size_t>(past)]);
        }
        Show(observation, world);
    }

    StepEnd Step(float const* action, float* observation, float* world, double* rewards)
    {
        gate_ = std::clamp(static_cast<int>(action[0]), 0, parts::Bins - 1);
        travelled_ += speed_;
        ++steps_;
        ++sinceDrop_;
        double right = 0.0;
        double wrong = 0.0;
        // A part that reaches the gate drops in the bin selected now.
        while (next_ < parts::PartsPerEpisode && parts_[next_].x + travelled_ >= parts::Gate)
        {
            int const truth = parts_[next_].Bin();
            bool const good = gate_ == truth;
            (good ? right : wrong) += 1.0;
            sorted_[static_cast<std::size_t>(truth)] += good ? 1 : 0;
            ++inBin_[static_cast<std::size_t>(gate_)];
            outcome_ = good ? 1 : -1;
            choice_ = gate_;
            truth_ = truth;
            sinceDrop_ = 0;
            ++next_;
        }
        rewards[0] = weights_[0] * right;
        rewards[1] = -weights_[1] * wrong;

        for (std::size_t past = History - 1; past > 0; --past) history_[past] = history_[past - 1];
        Camera(travelled_, history_[0]);
        Show(observation, world);
        return next_ == parts::PartsPerEpisode ? StepEnd::Terminated : StepEnd::Running;
    }

    // Share of parts sorted right: all of them, then each kind of good part, then the defects.
    void EpisodeMetrics(double* metrics) const
    {
        int total = 0;
        for (int bin = 0; bin < parts::Bins; ++bin)
        {
            int const right = sorted_[static_cast<std::size_t>(bin)];
            total += right;
            metrics[1 + bin] = static_cast<double>(right) / PerBin;
        }
        metrics[0] = static_cast<double>(total) / parts::PartsPerEpisode;
    }

    void SetWeights(double const* weights) { std::copy_n(weights, weights_.size(), weights_.begin()); }
    void Weights(double* weights) const { std::copy(weights_.begin(), weights_.end(), weights); }

private:
    // Each episode brings the same number of parts for each of the five bins, in a random order.
    static constexpr int PerBin = parts::PartsPerEpisode / parts::Bins;
    static constexpr int History = parts::FrameStride * (parts::Frames - 1) + 1;
    static constexpr int TextureLength = 128;   // the belt's grain repeats after this many pixels

    using Image = std::array<float, parts::Pixels>;

    struct Part
    {
        float x = 0.0F;   // position on the belt: where it is in the picture when the belt has not moved
        float y = 0.0F;
        float angle = 0.0F;
        float scale = 1.0F;
        parts::Kind kind = parts::Screw;
        bool defect = false;

        int Bin() const { return defect ? parts::Reject : static_cast<int>(kind); }
    };

    float Uniform(float low, float high)
    {
        return std::uniform_real_distribution<float>(low, high)(random_);
    }

    void NewParts()
    {
        std::array<int, parts::PartsPerEpisode> bins{};
        for (int i = 0; i < parts::PartsPerEpisode; ++i) bins[static_cast<std::size_t>(i)] = i / PerBin;
        std::shuffle(bins.begin(), bins.end(), random_);

        float x = Uniform(0.0F, 20.0F);
        for (std::size_t i = 0; i < parts_.size(); ++i)
        {
            Part& part = parts_[i];
            part.defect = bins[i] == parts::Reject;
            part.kind = static_cast<parts::Kind>(part.defect ? static_cast<int>(random_() % parts::Kinds) : bins[i]);
            part.x = x;
            part.y = 0.5F * parts::Height + Uniform(-2.5F, 2.5F);
            part.angle = Uniform(-3.14159265F, 3.14159265F);
            part.scale = Uniform(0.92F, 1.08F);
            x -= Uniform(20.0F, 30.0F);
        }
    }

    // What changes from one game to the next: the belt, the metal and the light.
    void NewLook()
    {
        beltTone_ = Uniform(0.14F, 0.28F);
        metalTone_ = Uniform(0.66F, 0.86F);
        slopeX_ = Uniform(-0.3F, 0.3F);
        slopeY_ = Uniform(-0.3F, 0.3F);
        lightAngle_ = Uniform(-3.14159265F, 3.14159265F);
        grainSeed_ = static_cast<std::uint32_t>(random_()) | 1U;
        for (float& grain : texture_) grain = Uniform(-0.04F, 0.04F);
    }

    // A small fast generator for the noise of the camera.
    float Noise()
    {
        grainSeed_ ^= grainSeed_ << 13U;
        grainSeed_ ^= grainSeed_ >> 17U;
        grainSeed_ ^= grainSeed_ << 5U;
        return static_cast<float>(grainSeed_ >> 8U) * (1.0F / 16777216.0F) - 0.5F;
    }

    // One picture of the camera when the belt has moved by `travelled` pixels.
    void Camera(float travelled, Image& image)
    {
        // The belt: a grain that moves with it, and a seam every 16 pixels.
        for (int column = 0; column < parts::Width; ++column)
        {
            float const along = static_cast<float>(column) + 0.5F - travelled;
            float const floor = std::floor(along);
            float const blend = along - floor;
            int const first = ((static_cast<int>(floor) % TextureLength) + TextureLength) % TextureLength;
            int const second = (first + 1) % TextureLength;
            float const seam = std::max(0.0F, 1.0F - std::abs(std::fmod(along, 16.0F) + (along < 0.0F ? 16.0F : 0.0F) - 8.0F));
            for (int row = 0; row < parts::Height; ++row)
            {
                float const grain = texture_[static_cast<std::size_t>((first + 7 * row) % TextureLength)] * (1.0F - blend)
                    + texture_[static_cast<std::size_t>((second + 7 * row) % TextureLength)] * blend;
                image[static_cast<std::size_t>(row * parts::Width + column)] = beltTone_ + grain + 0.07F * seam;
            }
        }

        for (std::size_t i = static_cast<std::size_t>(next_); i < parts_.size(); ++i) Draw(parts_[i], travelled, image);

        // Uneven light, then the noise of the sensor.
        for (int row = 0; row < parts::Height; ++row)
        {
            float const down = (static_cast<float>(row) + 0.5F) / parts::Height - 0.5F;
            for (int column = 0; column < parts::Width; ++column)
            {
                float const across = (static_cast<float>(column) + 0.5F) / parts::Width - 0.5F;
                float& pixel = image[static_cast<std::size_t>(row * parts::Width + column)];
                pixel = std::clamp(pixel * (1.0F + slopeX_ * across + slopeY_ * down) + 0.08F * Noise(), 0.0F, 1.0F);
            }
        }
    }

    // Antialiased: a pixel takes the metal's colour in proportion to how much of it the part covers.
    void Draw(Part const& part, float travelled, Image& image) const
    {
        float const x = part.x + travelled;
        float const reach = parts::Reach * part.scale + 1.0F;
        if (x + reach <= 0.0F || x - reach >= parts::Width) return;

        float const cosine = std::cos(part.angle) / part.scale;
        float const sine = std::sin(part.angle) / part.scale;
        int const left = std::max(0, static_cast<int>(std::floor(x - reach)));
        int const right = std::min(parts::Width - 1, static_cast<int>(std::floor(x + reach)));
        int const top = std::max(0, static_cast<int>(std::floor(part.y - reach)));
        int const bottom = std::min(parts::Height - 1, static_cast<int>(std::floor(part.y + reach)));
        for (int row = top; row <= bottom; ++row)
        {
            float const dy = static_cast<float>(row) + 0.5F - part.y;
            for (int column = left; column <= right; ++column)
            {
                float const dx = static_cast<float>(column) + 0.5F - x;
                if (dx * dx + dy * dy > reach * reach) continue;
                float const distance = part.scale
                    * parts::Distance(part.kind, part.defect, cosine * dx + sine * dy, cosine * dy - sine * dx);
                float const cover = std::clamp(0.5F - distance, 0.0F, 1.0F);
                if (cover <= 0.0F) continue;
                // One side of the metal catches the light.
                float const shine = 0.015F * (dx * std::cos(lightAngle_) + dy * std::sin(lightAngle_));
                float& pixel = image[static_cast<std::size_t>(row * parts::Width + column)];
                pixel += cover * (metalTone_ + shine - pixel);
            }
        }
    }

    void Show(float* observation, float* world) const
    {
        static_assert(Layout::Observation::Size == parts::Frames * parts::Pixels, "task.json and parts.hpp differ");
        // The oldest picture first.
        for (int frame = 0; frame < parts::Frames; ++frame)
        {
            Image const& image = history_[static_cast<std::size_t>(parts::FrameStride * (parts::Frames - 1 - frame))];
            std::copy(image.begin(), image.end(), observation + frame * parts::Pixels);
        }

        if (world == nullptr) return;
        world[0] = travelled_;
        world[1] = speed_;
        world[2] = static_cast<float>(gate_);
        world[3] = static_cast<float>(outcome_);
        world[4] = static_cast<float>(choice_);
        world[5] = static_cast<float>(truth_);
        world[6] = static_cast<float>(sinceDrop_);
        world[7] = static_cast<float>(steps_);
        for (int bin = 0; bin < parts::Bins; ++bin)
        {
            world[8 + bin] = static_cast<float>(inBin_[static_cast<std::size_t>(bin)]);
            world[13 + bin] = static_cast<float>(sorted_[static_cast<std::size_t>(bin)]);
        }
        for (std::size_t i = 0; i < parts_.size(); ++i)
        {
            float* const values = world + 18 + 6 * i;
            values[0] = parts_[i].x + travelled_;
            values[1] = parts_[i].y;
            values[2] = parts_[i].angle;
            values[3] = parts_[i].scale;
            values[4] = static_cast<float>(parts_[i].kind);
            values[5] = parts_[i].defect ? 1.0F : 0.0F;
        }
        // The last picture, for the visualiser: a replay keeps the world, not the observation.
        std::copy(history_[0].begin(), history_[0].end(), world + 18 + 6 * parts_.size());
    }

    std::mt19937 random_;
    std::array<double, Layout::Reward::Count> weights_;
    std::array<Part, parts::PartsPerEpisode> parts_{};
    std::array<Image, History> history_{};   // history_[0] is the newest picture
    std::array<float, TextureLength> texture_{};
    std::array<int, parts::Bins> inBin_{};
    std::array<int, parts::Bins> sorted_{};
    std::uint32_t grainSeed_ = 1;
    float beltTone_ = 0.2F;
    float metalTone_ = 0.75F;
    float slopeX_ = 0.0F;
    float slopeY_ = 0.0F;
    float lightAngle_ = 0.0F;
    float speed_ = 4.0F;
    float travelled_ = 0.0F;
    int steps_ = 0;
    int next_ = 0;
    int gate_ = 0;
    int outcome_ = 0;
    int choice_ = 0;
    int truth_ = 0;
    int sinceDrop_ = 0;
};

constexpr std::size_t WorldSize = 18 + 6 * parts::PartsPerEpisode + parts::Pixels;

PPOKIT_ENVIRONMENT(Conveyor, "conveyor", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
