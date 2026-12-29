// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "team_report_json.hpp"

#include "ppokit/schema/json_count.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ppokit::runtime {
namespace {
using Json = nlohmann::ordered_json;
using schema::detail::CountOf;
constexpr char const* Version = "ppokit.team-diagnostics/1";

void Require(bool condition)
{
    if (!condition) throw std::invalid_argument("Invalid MAPPO diagnostic sample");
}

double Number(Json const& value)
{
    Require(value.is_number());
    double const x = value.get<double>();
    Require(std::isfinite(x));
    return x;
}

Json Optional(std::optional<double> x) { return x ? Json(*x) : Json(nullptr); }
} // namespace

Json TeamReportJson(TeamReport const& report)
{
    Json result{{"schema", Version}, {"slots", Json::array()}, {"roles", Json::array()},
        {"pairs", Json::array()}, {"gradient_note", report.gradientNote}};
    for (auto const& slot : report.slots)
    {
        Json heads = Json::array();
        for (auto const& head : slot.heads)
            heads.push_back({{"name", head.name}, {"active", head.active}, {"eligible", head.eligible},
                {"saturated", head.saturated}, {"entropy_sum", head.entropy}});
        result["slots"].push_back({{"identity", slot.identity}, {"role", slot.role}, {"members", slot.members},
            {"active", slot.active}, {"terminated", slot.terminated}, {"truncated", slot.truncated},
            {"reward_sum", slot.reward}, {"absolute_reward_sum", slot.absoluteReward},
            {"advantage_sum", slot.advantage}, {"value_sum", slot.value}, {"heads", std::move(heads)}});
    }
    for (auto const& role : report.roles)
        result["roles"].push_back({{"name", role.name}, {"rows", role.rows}, {"norm", Optional(role.norm)}});
    for (auto const& pair : report.pairs)
        result["pairs"].push_back({{"first", pair.first}, {"second", pair.second}, {"cosine", Optional(pair.cosine)}});
    return result;
}

TeamReport ReadTeamReport(Json const& value)
{
    auto const& slots = value.at("slots");
    auto const& roles = value.at("roles");
    auto const& pairs = value.at("pairs");
    Require(value.at("schema") == Version && slots.is_array() && slots.size() >= 2 && slots.size() <= 256
        && roles.is_array() && roles.size() <= 16 && pairs.is_array() && pairs.size() <= 120);
    TeamReport report;
    report.gradientNote = value.at("gradient_note").get<std::string>();
    for (auto const& item : slots)
    {
        TeamReport::Slot slot;
        slot.identity = item.at("identity").get<std::string>();
        slot.role = item.at("role").get<std::string>();
        Require((slot.identity.empty() || ValidTeamLabel(slot.identity))
            && (slot.role.empty() || ValidTeamLabel(slot.role))
            && (report.slots.empty() || (slot.identity.empty() == report.slots[0].identity.empty()
                && slot.role.empty() == report.slots[0].role.empty())));
        if (!slot.identity.empty())
            Require(std::none_of(report.slots.begin(), report.slots.end(),
                [&](auto const& previous) { return previous.identity == slot.identity; }));
        slot.members = CountOf<std::size_t>(item.at("members"));
        slot.active = CountOf<std::size_t>(item.at("active"));
        slot.terminated = CountOf<std::size_t>(item.at("terminated"));
        slot.truncated = CountOf<std::size_t>(item.at("truncated"));
        slot.reward = Number(item.at("reward_sum"));
        slot.absoluteReward = Number(item.at("absolute_reward_sum"));
        slot.advantage = Number(item.at("advantage_sum"));
        slot.value = Number(item.at("value_sum"));
        Require(slot.active <= slot.members && slot.terminated <= slot.members
            && slot.truncated <= slot.members - slot.terminated && slot.absoluteReward >= std::abs(slot.reward));
        auto const& heads = item.at("heads");
        Require(heads.is_array() && !heads.empty() && heads.size() <= 4096 / slots.size());
        Require(report.slots.empty() || report.slots[0].heads.size() == heads.size());
        for (auto const& h : heads)
        {
            TeamReport::Head head;
            head.name = h.at("name").get<std::string>();
            Require(report.slots.empty() || report.slots[0].heads[slot.heads.size()].name == head.name);
            head.active = CountOf<std::size_t>(h.at("active"));
            head.eligible = CountOf<std::size_t>(h.at("eligible"));
            head.saturated = CountOf<std::size_t>(h.at("saturated"));
            head.entropy = Number(h.at("entropy_sum"));
            Require(head.active <= slot.active && head.eligible <= head.active && head.saturated <= head.eligible);
            slot.heads.push_back(std::move(head));
        }
        report.slots.push_back(std::move(slot));
    }
    for (auto const& item : roles)
    {
        TeamReport::Role role;
        role.name = item.at("name").get<std::string>();
        Require(!role.name.empty() && role.name.size() <= 64
            && std::none_of(report.roles.begin(), report.roles.end(), [&](auto const& r) { return r.name == role.name; })
            && std::any_of(report.slots.begin(), report.slots.end(), [&](auto const& s) { return s.role == role.name; }));
        role.rows = CountOf<std::size_t>(item.at("rows"));
        auto remaining = role.rows;
        for (auto const& slot : report.slots)
            if (slot.role == role.name) remaining -= std::min(remaining, slot.active);
        Require(!remaining);
        if (!item.at("norm").is_null())
        {
            role.norm = Number(item.at("norm"));
            Require(role.rows && *role.norm >= 0.);
        }
        report.roles.push_back(std::move(role));
    }
    for (auto const& slot : report.slots)
        Require(slot.role.empty() || std::any_of(report.roles.begin(), report.roles.end(),
            [&](auto const& role) { return role.name == slot.role; }));
    Require(pairs.size() == (roles.empty() ? 0 : roles.size() * (roles.size() - 1) / 2));
    for (auto const& item : pairs)
    {
        TeamReport::Pair pair{CountOf<std::size_t>(item.at("first")), CountOf<std::size_t>(item.at("second")), {}};
        Require(pair.first < pair.second && pair.second < roles.size()
            && std::none_of(report.pairs.begin(), report.pairs.end(), [&](auto const& previous) {
                return previous.first == pair.first && previous.second == pair.second;
            }));
        if (!item.at("cosine").is_null())
        {
            pair.cosine = Number(item.at("cosine"));
            Require(std::abs(*pair.cosine) <= 1. && report.roles[pair.first].norm.value_or(0.) > 0.
                && report.roles[pair.second].norm.value_or(0.) > 0.);
        }
        report.pairs.push_back(pair);
    }
    return report;
}

std::string EncodeTeamReport(TeamReport const& report) { return TeamReportJson(report).dump(); }
TeamReport DecodeTeamReport(std::string const& text) { return ReadTeamReport(Json::parse(text)); }
} // namespace ppokit::runtime
