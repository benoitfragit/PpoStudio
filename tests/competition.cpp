// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "ppokit/runtime/competition.hpp"
#include <iostream>
#include <stdexcept>

using namespace ppokit::runtime;

static void Require(bool ok)
{
    if (!ok) throw std::runtime_error("competition invariant failed");
}

int main()
{
    auto const plan = ParseCompetition(R"({"schema":"ppokit.competition/1","keep":2,"every":3,"scripted":0})");
    Require(plan.every == 3 && plan.keep == 2);
    for (auto text : {R"({"keep":1})", R"({"schema":"ppokit.competition/1","every":0})",
                      R"({"schema":"ppokit.competition/1","scripted":2})",
                      R"({"schema":"ppokit.competition/1","evrey":1})",
                      R"({"schema":"ppokit.competition/1","keep":2,"keep":4})"})
    {
        bool rejected = false;
        try { (void)ParseCompetition(text); }
        catch (std::exception const&) { rejected = true; }
        Require(rejected);
    }
    MatchRecord record;
    record.Add(1);
    record.Add(-1);
    record.Add(0);
    Require(record.Games() == 3 && record.Score() == 0.5);
    bool rejected = false;
    try { record.Add(2); }
    catch (std::exception const&) { rejected = true; }
    Require(rejected && record.Games() == 3);
    std::cout << "Competition contracts passed\n";
}
