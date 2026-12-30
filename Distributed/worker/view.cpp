// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file Distributed/worker/view.cpp
 * @brief The sentences.
 */
#include "worker/view.hpp"

#include <tuple>

namespace ppokit::distributed::worker {
namespace {

std::string StateLine(ServiceState const& state)
{
    if (state.desk.busy) return "Helping " + state.desk.main + (state.desk.project.empty() ? "" : ": " + state.desk.project);
    if (state.mains.empty()) return "Waiting";
    std::string mains;
    for (std::string const& main : state.mains) mains += (mains.empty() ? "" : ", ") + main;
    return "Waiting, connected to " + mains;
}

std::string QuestionText(Question const& question)
{
    if (question.changed)
        return "The programs of '" + question.project + "', sent by " + question.main + ", are not those you allowed. Let them run on this computer?";
    return question.main + " wants to run '" + question.project + "' on this computer. Its programs can do all that you can do here: allow it only if you "
        "know this project.";
}

} // namespace

bool View::operator==(View const& other) const
{
    auto const all = [](View const& view) { return std::tie(view.name, view.code, view.state, view.problem, view.questionNumber, view.question, view.helping); };
    return all(*this) == all(other);
}

View MakeView(ServiceState const& state)
{
    View view;
    view.name = state.name;
    view.code = state.code;
    view.state = StateLine(state);
    view.problem = state.problem;
    if (view.problem.empty() && !state.address.empty() && state.mains.empty()) view.problem = "Calling " + state.address + "...";
    view.helping = state.desk.busy;
    if (state.desk.question)
    {
        view.questionNumber = state.desk.question->number;
        view.question = QuestionText(*state.desk.question);
    }
    return view;
}

Decision Decide(bool allow, bool always) noexcept
{
    if (!allow) return Decision::Refuse;
    return always ? Decision::AllowAlways : Decision::Allow;
}

std::optional<Decision> ParseDecision(std::string const& typed)
{
    std::string word;
    for (char const character : typed)
        if (character > ' ') word += character >= 'A' && character <= 'Z' ? static_cast<char>(character - 'A' + 'a') : character;
    if (word == "y" || word == "yes") return Decision::Allow;
    if (word == "a" || word == "always") return Decision::AllowAlways;
    if (word == "n" || word == "no") return Decision::Refuse;
    return std::nullopt;
}

} // namespace ppokit::distributed::worker
