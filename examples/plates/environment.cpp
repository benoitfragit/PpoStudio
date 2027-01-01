// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "plates.hpp"
#include "plates_layout.hpp"
#include "synthetic.hpp"

#include "ppokit/environment/sdk.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Layout = placa::TaskLayout;
using namespace plates;
constexpr std::size_t WorldSize = Packed + 2 * Digits;
static_assert(Layout::Observation::Size == Pixels && Layout::Action::Size == Digits && Layout::Reward::Count == 1);

// Each instance reads only the split it needs. Never substitute generated images for a broken import.
std::vector<Sample> Load(std::filesystem::path const& path, std::size_t count)
{
    if (!std::filesystem::is_regular_file(path))
        throw std::runtime_error("Expected a regular file in data/" + path.filename().string());
    std::ifstream file(path, std::ios::binary);
    char header[8];
    if (!file.read(header, sizeof header) || std::string(header, sizeof header) != "PLATES1\n" ||
        std::filesystem::file_size(path) != sizeof header + count * (Pixels + Digits))
        throw std::runtime_error("Missing or invalid " + path.filename().string() + ". Run prepare.py in a clean copy.");

    std::vector<Sample> samples(count);
    for (Sample& sample : samples)
    {
        if (!file.read(reinterpret_cast<char*>(sample.pixels.data()), Pixels)
            || !file.read(reinterpret_cast<char*>(sample.labels.data()), Digits))
            throw std::runtime_error("Incomplete plate record.");
        for (std::size_t i = 0; i < Digits; ++i)
            if (sample.labels[i] >= (i < 3 ? 26 : 10)) throw std::runtime_error("Invalid plate character.");
    }
    return samples;
}

class Plates final
{
public:
    static constexpr std::size_t MetricCount = 3;
    static constexpr bool ParallelInstances = true;

    Plates(std::filesystem::path const& project, std::uint64_t seed)
        : data_(project / "data"), photos_(std::filesystem::exists(std::filesystem::symlink_status(data_))),
          random_(static_cast<std::uint32_t>(seed))
    {
        if (photos_ && !std::filesystem::is_directory(data_))
            throw std::runtime_error("The data folder is missing or inaccessible. Check the OpenALPR import.");
    }

    void SetLearning(bool learning) { learning_ = learning; }

    // The teacher supplies the seven target actions. Only pixels go to the actor.
    void Teacher(float* action) const
    {
        if (photos_) throw std::runtime_error("Record demonstrations only on generated plates, without data/.");
        std::copy(current_.labels.begin(), current_.labels.end(), action);
    }

    void Reset(float* observation, float* world)
    {
        if (!photos_) Generate(current_, random_);
        else if (learning_)
        {
            if (training_.empty()) training_ = Load(data_ / "train.bin", 74);
            current_ = training_[random_() % training_.size()];
        }
        else
        {
            // Play walks the validation set. Confirmation is only requested by its evaluation suite.
            if (validation_.empty()) validation_ = Load(data_ / "validation.bin", 12);
            current_ = validation_[next_++ % validation_.size()];
        }
        Start(observation, world);
    }

    void ResetEvaluation(std::uint32_t seed, std::uint32_t episode, std::uint32_t episodes,
        float* observation, float* world)
    {
        if (!photos_)
        {
            std::seed_seq sequence{seed, episode};
            std::mt19937 generator(sequence);
            Generate(current_, generator);
        }
        else if (seed == 2001 && episodes == 12 && episode < episodes)
        {
            if (validation_.empty()) validation_ = Load(data_ / "validation.bin", 12);
            current_ = validation_[episode];
        }
        else if (seed == 7001 && episodes == 28 && episode < episodes)
        {
            if (test_.empty()) test_ = Load(data_ / "test.bin", 28);
            current_ = test_[episode];
        }
        else throw std::invalid_argument("OpenALPR BR needs seed 2001 with 12 episodes or 7001 with 28.");
        Start(observation, world);
    }

    ppokit::runtime::StepEnd Step(float const* action, float* observation, float* world, double* rewards)
    {
        std::size_t hits = 0;
        for (std::size_t i = 0; i < Digits; ++i)
        {
            float const value = action[i];
            if (!std::isfinite(value) || value != std::trunc(value) || value < 0 || value >= (i < 3 ? 26 : 10))
                throw std::invalid_argument("Expected three letter indices followed by four digit indices.");
            hits += value == current_.labels[i];
        }
        fraction_ = static_cast<double>(hits) / Digits;
        rewards[0] = weight_ * fraction_;
        std::fill_n(observation, Pixels, 0.F);
        if (world) Publish(world, action);
        return ppokit::runtime::StepEnd::Terminated;
    }

    void EpisodeMetrics(double* metrics) const
    {
        metrics[0] = fraction_;
        metrics[1] = fraction_ == 1.0 ? 1.0 : 0.0;
        metrics[2] = photos_ ? 1.0 : 0.0;
    }

    void SetWeights(double const* weights) { weight_ = weights[0]; }
    void Weights(double* weights) const { weights[0] = weight_; }

private:
    void Start(float* observation, float* world)
    {
        fraction_ = 0.0;
        std::transform(current_.pixels.begin(), current_.pixels.end(), observation,
            [](std::uint8_t pixel) { return pixel / 255.F; });
        if (world) Publish(world, nullptr);
    }

    void Publish(float* world, float const* action) const
    {
        for (std::size_t i = 0; i < Pixels; i += 3)
        {
            std::uint32_t value = current_.pixels[i];
            if (i + 1 < Pixels) value |= static_cast<std::uint32_t>(current_.pixels[i + 1]) << 8U;
            if (i + 2 < Pixels) value |= static_cast<std::uint32_t>(current_.pixels[i + 2]) << 16U;
            world[i / 3] = static_cast<float>(value);
        }
        for (std::size_t i = 0; i < Digits; ++i)
        {
            world[Packed + i] = action ? action[i] : -1.F;
            world[Packed + Digits + i] = action ? current_.labels[i] : -1.F;
        }
    }

    std::filesystem::path const data_;
    bool const photos_;
    std::mt19937 random_;
    bool learning_ = true;
    std::vector<Sample> training_, validation_, test_;
    Sample current_;
    std::size_t next_ = 0;
    double weight_ = Layout::Reward::DefaultWeights[0];
    double fraction_ = 0.0;
};
} // namespace

PPOKIT_ENVIRONMENT(Plates, "placa", Layout::Observation::Size, Layout::Action::Size, Layout::Reward::Count, WorldSize)
