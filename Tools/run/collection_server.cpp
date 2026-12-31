// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "collection_server.hpp"

#include "campaign_messages.hpp"
#include "campaign_server.hpp"
#include "collection.hpp"
#include "collection_messages.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <thread>

namespace ppokit::tools {
namespace {

using distributed::Bytes;
using Clock = std::chrono::steady_clock;

/** @brief The orders of the training, read by a thread of their own: one that arrives interrupts the work in progress. */
class Orders final
{
public:
    explicit Orders(distributed::ProgramMessages& messages) : reader_([this, &messages] { Read(messages); }) {}
    /** @brief Returns once the training is gone: only then does its reading end. */
    ~Orders() { reader_.join(); }

    /** @brief The next order; nothing once the training is gone. */
    std::optional<Bytes> Next()
    {
        std::unique_lock<std::mutex> lock(mutex_);
        arrived_.wait(lock, [this] { return gone_ || !waiting_.empty(); });
        if (gone_) return std::nullopt;
        Bytes order = std::move(waiting_.front());
        waiting_.pop_front();
        interrupted_ = !waiting_.empty();
        return order;
    }

    /** @brief Whether what is being done is already of no use. */
    std::atomic<bool> const& Interrupted() const noexcept { return interrupted_; }

private:
    void Read(distributed::ProgramMessages& messages) noexcept
    {
        try
        {
            while (std::optional<Bytes> order = messages.Receive())
            {
                std::lock_guard<std::mutex> const lock(mutex_);
                waiting_.push_back(std::move(*order));
                interrupted_ = true;
                arrived_.notify_one();
            }
        }
        catch (std::exception const& problem)
        {
            std::cerr << problem.what() << std::endl;
        }
        std::lock_guard<std::mutex> const lock(mutex_);
        gone_ = true;
        interrupted_ = true;
        arrived_.notify_one();
    }

    std::mutex mutex_;
    std::condition_variable arrived_;
    std::deque<Bytes> waiting_;
    bool gone_ = false;
    std::atomic<bool> interrupted_{false};
    std::thread reader_;
};

class CollectionServer final
{
public:
    CollectionServer(RunSetup const& setup, std::size_t threads, distributed::ProgramMessages& messages)
        : messages_(messages), folder_(std::filesystem::current_path()), opponents_(folder_ / "opponents"),
          player_(setup, threads, opponents_), campaigns_(setup, threads, folder_ / "episodes"), environments_(setup.environments)
    {
        // Those of a former training: this one sends all that it plays against.
        std::error_code ignored;
        std::filesystem::remove_all(opponents_, ignored);
    }

    void Answer(Bytes const& message, std::atomic<bool> const& interrupted)
    {
        if (IsCampaignMessage(message))
        {
            if (auto const answer = campaigns_.Answer(message)) messages_.Send(*answer);
            return;
        }
        CollectionMessageHead const head = HeadOf(message);
        std::optional<Bytes> failure;
        try
        {
            Do(head, message, interrupted);
        }
        catch (std::exception const& problem)
        {
            failure = EncodeFailed(head.number, problem.what());
        }
        if (failure) messages_.Send(*failure);
    }

private:
    void Do(CollectionMessageHead const& head, Bytes const& message, std::atomic<bool> const& interrupted)
    {
        std::uint64_t const number = head.number;
        switch (head.kind)
        {
        case CollectionMessageKind::Prepare: messages_.Send(Encode(number, player_.Prepare(ReadStart(message, environments_)))); return;
        case CollectionMessageKind::Stage: messages_.Send(Encode(number, player_.ApplyStage(ReadStage(message)))); return;
        case CollectionMessageKind::Weights: messages_.Send(Encode(number, player_.SetWeights(ReadWeights(message)))); return;
        case CollectionMessageKind::Policy: Keep(ReadPolicy(message)); return;
        case CollectionMessageKind::Collect:
        {
            SayWorking(number);
            for (CollectedSpan const& collected : player_.Collect(ReadOrder(message), interrupted)) messages_.Send(Encode(number, collected));
            return;
        }
        case CollectionMessageKind::Measure:
        {
            MeasureMessage const measure = ReadMeasure(message);
            messages_.Send(Encode(number, player_.Measure(measure.order, std::chrono::milliseconds(measure.milliseconds)), measure.answerBytes));
            return;
        }
        default: throw std::runtime_error("an answer is not an order");
        }
    }

    /** @brief While it plays, the training hears that it does: a game that hangs says nothing more. */
    void SayWorking(std::uint64_t number)
    {
        static constexpr std::chrono::milliseconds Period{500};
        player_.Watch({[this, number, said = Clock::now()]() mutable {
            if (Clock::now() - said < Period) return;
            messages_.Send(EncodeWorking(number));
            said = Clock::now();
        }, nullptr, 0});
    }

    void Keep(PolicyMessage const& policy)
    {
        std::filesystem::create_directories(opponents_);
        std::ofstream stream(opponents_ / (policy.digest + ".ppokit"), std::ios::binary);
        stream.write(policy.bytes.data(), static_cast<std::streamsize>(policy.bytes.size()));
        stream.close();
        if (!stream) throw std::runtime_error("an opponent cannot be written to " + opponents_.u8string());
    }

    distributed::ProgramMessages& messages_;
    std::filesystem::path folder_;
    std::filesystem::path opponents_;
    LocalPlayer player_;
    CampaignServer campaigns_;
    std::size_t environments_;
};

} // namespace

int ServeCollection(RunSetup const& setup, std::size_t threads, distributed::ProgramMessages& messages)
{
    CollectionServer server(setup, threads, messages);
    Orders orders(messages);
    while (std::optional<Bytes> const order = orders.Next()) server.Answer(*order, orders.Interrupted());
    return 0;
}

} // namespace ppokit::tools
