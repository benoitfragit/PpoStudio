// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file studio/computers_panel.cpp
 * @brief Drawing of the computers that share the work (studio/computers_panel.hpp).
 */
#include "computers_panel.hpp"

#include "launch_settings.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string_view>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

constexpr char AddWindow[] = "Add a computer";
constexpr float AddWindowWidthInEms = 30.F;
constexpr float CodeWidthInEms = 15.F;
constexpr float DetailColumnInEms = 8.F;
constexpr float NameWidthInEms = 12.F;
constexpr float ThreadsWidthInEms = 7.F;
constexpr float AdviceWidthInEms = 28.F;
constexpr float DotInEms = 0.55F;
/** @brief Widths of the columns of a row: name, threads, part of the work, switch, details. */
constexpr float RowColumnsInEms[] = {11.F, 6.F, 4.F, 4.F, 4.5F};
constexpr int MostThreads = 65535;

ImVec2 LastItemCenter()
{
    ImVec2 const from = ImGui::GetItemRectMin();
    ImVec2 const to = ImGui::GetItemRectMax();
    return {0.5F * (from.x + to.x), 0.5F * (from.y + to.y)};
}

/** @brief The dot of a computer, then its name: what the color means is their tooltip. */
void NameWithDot(editor::ComputerDot dot, std::string const& name, std::string const& meaning)
{
    float const em = ImGui::GetFontSize();
    float const diameter = em * DotInEms;
    ImVec2 const corner = ImGui::GetCursorScreenPos();
    ImGui::BeginGroup();
    ImGui::Dummy(ImVec2(diameter, ImGui::GetFrameHeight()));
    ImGui::GetWindowDrawList()->AddCircleFilled(ImVec2(corner.x + diameter * 0.5F, corner.y + ImGui::GetFrameHeight() * 0.5F), diameter * 0.5F,
        ImGui::GetColorU32(ComputerDotColor(dot)));
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(name.c_str());
    ImGui::EndGroup();
    ItemTooltip(meaning.c_str());
}

/** @brief Name of a detail, then the cursor in the column of the values. */
void Detail(char const* label)
{
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", label);
    ImGui::SameLine(ImGui::GetCursorStartPos().x + ImGui::GetFontSize() * DetailColumnInEms);
}

std::string ThreadsText(std::size_t threads)
{
    return threads == 0 ? std::string() : std::to_string(threads) + (threads == 1 ? " thread" : " threads");
}

/** @brief Whether the computer answers: it is counted in an estimate, also while that estimate makes it busy. */
bool Answers(editor::Computer const& computer)
{
    return computer.state == editor::ComputerState::Ready || computer.state == editor::ComputerState::Busy;
}

} // namespace

ImVec4 ComputerDotColor(editor::ComputerDot dot) noexcept
{
    switch (dot)
    {
    case editor::ComputerDot::Green:
        return HealthColor(editor::Health::Good);
    case editor::ComputerDot::Orange:
        return HealthColor(editor::Health::Watch);
    case editor::ComputerDot::Red:
        return UnavailableRed;
    case editor::ComputerDot::Grey:
        break;
    }
    return FaintText;
}

void ComputersPanel::Poll()
{
    session_.Watch(std::exchange(watching_, false));
    session_.Poll();
    TakeAnswers();
}

void ComputersPanel::TakeAnswers()
{
    while (std::optional<editor::ComputersAnswer> const answer = session_.TakeAnswer())
    {
        std::string const& verb = answer->request.front();
        if (verb == "add")
        {
            added_ = answer->done;
            addProblem_ = answer->done ? std::string() : answer->text;
            // The new row is what says that it worked.
            if (answer->done) shown_ = true;
            continue;
        }
        problem_ = answer->done ? std::string() : answer->text;
        // "PC-Salon: 0.31 ms round trip, ...": its row already says which computer it is.
        std::size_t const measured = answer->text.find(": ");
        if (verb == "test" && answer->done) measure_ = measured == std::string::npos ? answer->text : answer->text.substr(measured + 2);
    }
}

std::string ComputersPanel::Promise()
{
    return session_.Available() && session_.OthersEnabled() && session_.Estimated() ? session_.Estimated()->Headline() : std::string();
}

bool ComputersPanel::Draw(ComputersContext const& context)
{
    hotspots_ = Hotspots{};
    if (!session_.Available()) return false;
    ImGui::PushID("computers");
    bool const enabled = session_.OthersEnabled();
    std::vector<editor::Computer> const others = session_.Seen().Added();
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Computers");
    HelpMark("Other computers of your network can play a part of the episodes. The learning, the project and the agents stay on this one.");
    ImGui::SameLine(ImGui::GetFontSize() * LaunchValueColumnInEms);
    ImGui::TextUnformatted(session_.Seen().Summary().c_str());
    ImGui::SameLine();
    bool agreed = false;
    bool asked = false;
    bool const shown = !others.empty() && shown_.value_or(enabled);
    if (others.empty())
    {
        asked = ImGui::Button("Add computer...");
        hotspots_.add = LastItemCenter();
        ItemTooltip("Let another computer help this one.");
    }
    else
    {
        if (ImGui::TextLink(shown ? "Hide###fold" : "Show###fold")) shown_ = !shown;
        hotspots_.fold = LastItemCenter();
    }
    if (shown)
    {
        watching_ = true;
        ImGui::Indent();
        agreed = DrawOpened(context, others);
        asked = ImGui::Button("Add computer...");
        hotspots_.add = LastItemCenter();
        ImGui::Unindent();
    }
    if (asked)
    {
        code_.fill('\0');
        addProblem_.clear();
        added_ = false;
        notShown_ = false;
        codeFocus_ = true;
        ImGui::OpenPopup(AddWindow);
    }
    DrawAddWindow();
    ImGui::PopID();
    return agreed;
}

bool ComputersPanel::DrawOpened(ComputersContext const& context, std::vector<editor::Computer> const& others)
{
    if (!session_.Seen().problem.empty())
        StatusLine(editor::Health::Watch, "The other computers cannot be seen.", session_.Seen().problem.c_str());
    DrawRows(context, others);
    if (!problem_.empty()) StatusLine(editor::Health::Watch, "Nothing was changed.", problem_.c_str());
    return DrawPromise(context, others);
}

void ComputersPanel::DrawRows(ComputersContext const& context, std::vector<editor::Computer> const& others)
{
    auto const table = [](char const* id) {
        if (!ImGui::BeginTable(id, static_cast<int>(std::size(RowColumnsInEms)), ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_NoHostExtendX)) return false;
        for (float const width : RowColumnsInEms) ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, width * ImGui::GetFontSize());
        return true;
    };
    if (table("here"))
    {
        ImGui::TableNextColumn();
        NameWithDot(editor::ComputerDot::Green, "This computer", "It plays its part of the episodes, and does all the learning.");
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        static std::string const threads = ThreadsText(std::thread::hardware_concurrency()); // Once: the system reads a file.
        ImGui::TextColored(MutedText, "%s", threads.c_str());
        ImGui::TableNextColumn();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted(PartOf({}).c_str());
        ImGui::EndTable();
    }
    for (std::size_t position = 0; position < others.size(); ++position)
    {
        editor::Computer const& computer = others[position];
        ImGui::PushID(computer.id.c_str());
        // A table for each row: the details open under theirs at the whole width.
        if (table("row"))
        {
            bool const helps = std::find(context.helping.begin(), context.helping.end(), computer.id) != context.helping.end();
            DrawRow(computer, position, helps || session_.Estimating());
            ImGui::EndTable();
        }
        if (computer.enabled && !computer.advice.empty())
        {
            ImGui::Indent();
            // Its own lines: the window of the launch settings does not grow with a sentence.
            ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetFontSize() * AdviceWidthInEms);
            ImGui::TextColored(MutedText, "%s", computer.advice.c_str());
            ImGui::PopTextWrapPos();
            ImGui::Unindent();
        }
        if (opened_ == computer.id) DrawDetails(computer);
        ImGui::PopID();
    }
}

void ComputersPanel::DrawRow(editor::Computer const& computer, std::size_t position, bool helpsHere)
{
    ImGui::TableNextColumn();
    if (!computer.enabled) NameWithDot(editor::ComputerDot::Grey, computer.name, "Not used by the trainings.");
    else if (helpsHere && computer.state == editor::ComputerState::Busy) NameWithDot(editor::ComputerDot::Green, computer.name, "It is helping you now.");
    else NameWithDot(computer.Dot(), computer.name, computer.StateText());
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(MutedText, "%s", ThreadsText(computer.UsedThreads()).c_str());
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    if (std::string const part = computer.enabled ? PartOf(computer.id) : std::string(); !part.empty())
    {
        ImGui::TextUnformatted(part.c_str());
        ItemTooltip("Its part of the episodes.");
    }
    ImGui::TableNextColumn();
    bool enabled = computer.enabled;
    if (ImGui::Checkbox("Use", &enabled))
    {
        session_.Request({enabled ? "enable" : "disable", computer.id});
        if (enabled && session_.Estimated() && !session_.Estimated()->Counts(computer.id)) ++estimateRound_;
    }
    if (position == 0) hotspots_.use = LastItemCenter();
    ItemTooltip("Unchecked, this computer is left alone. It stays in the list.");
    ImGui::TableNextColumn();
    ImGui::AlignTextToFramePadding();
    bool const open = opened_ == computer.id;
    if (ImGui::TextLink(open ? "Close###details" : "Details###details"))
    {
        opened_ = open ? std::string() : computer.id;
        std::snprintf(name_.data(), name_.size(), "%s", computer.name.c_str());
        threads_ = static_cast<int>(computer.threads);
        removing_ = false;
        measure_.clear();
        problem_.clear();
    }
    if (position == 0) hotspots_.details = LastItemCenter();
}

void ComputersPanel::DrawDetails(editor::Computer const& computer)
{
    ImGui::Indent();
    ImGui::BeginGroup();
    Detail("Name");
    ImGui::SetNextItemWidth(ImGui::GetFontSize() * NameWidthInEms);
    bool const entered = ImGui::InputText("##name", name_.data(), name_.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    ImGui::SameLine();
    bool const renamed = name_[0] != '\0' && computer.name != name_.data();
    ImGui::BeginDisabled(!renamed);
    bool const rename = ImGui::Button("Rename") || (entered && renamed);
    ImGui::EndDisabled();
    if (rename) session_.Request({"rename", computer.id, name_.data()});
    DrawThreads(computer);
    Detail("Connection");
    std::vector<std::string> const* const requested = session_.Requested();
    bool const testing = requested != nullptr && requested->front() == "test";
    ImGui::BeginDisabled(testing || !Answers(computer));
    if (ImGui::Button(testing ? "Testing...###test" : "Test###test"))
    {
        measure_.clear();
        session_.Request({"test", computer.id});
    }
    ImGui::EndDisabled();
    ItemTooltip("Measures how fast this computer and that one talk to each other.");
    if (!measure_.empty())
    {
        ImGui::SameLine();
        ImGui::TextWrapped("%s", measure_.c_str());
    }
    if (!computer.address.empty())
    {
        Detail("Address");
        ImGui::TextUnformatted(computer.address.c_str());
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "PPOStudio %s (%s)", computer.version.c_str(), computer.variant.c_str());
    }
    DrawRemoval(computer);
    ImGui::EndGroup();
    ImGui::Unindent();
}

void ComputersPanel::DrawThreads(editor::Computer const& computer)
{
    Detail("Threads");
    bool all = threads_ == 0;
    bool changed = ImGui::Checkbox("All", &all);
    ItemTooltip("Uncheck it to keep a part of that computer for the person who uses it.");
    if (changed) threads_ = all ? 0 : static_cast<int>(std::max<std::size_t>(1, computer.offeredThreads / 2));
    if (threads_ != 0)
    {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(ImGui::GetFontSize() * ThreadsWidthInEms);
        ImGui::InputInt("##threads", &threads_);
        threads_ = std::clamp(threads_, 1, computer.offeredThreads == 0 ? MostThreads : static_cast<int>(computer.offeredThreads));
        // Sent once the number is typed, or a button released: not at each digit.
        changed = changed || ImGui::IsItemDeactivatedAfterEdit();
    }
    if (changed) session_.Request({"threads", computer.id, threads_ == 0 ? "all" : std::to_string(threads_)});
}

void ComputersPanel::DrawRemoval(editor::Computer const& computer)
{
    if (!removing_)
    {
        removing_ = ImGui::Button("Remove...");
        hotspots_.remove = LastItemCenter();
        return;
    }
    ImGui::AlignTextToFramePadding();
    ImGui::Text("Remove %s? Its code is needed to add it again.", computer.name.c_str());
    if (ImGui::Button("Remove"))
    {
        session_.Request({"remove", computer.id});
        opened_.clear();
    }
    hotspots_.confirmRemove = LastItemCenter();
    ImGui::SameLine();
    if (ImGui::Button("Keep")) removing_ = false;
}

std::string ComputersPanel::PartOf(std::string const& id) const
{
    if (!session_.Estimated()) return {};
    std::vector<editor::ComputerPart> const& parts = session_.Estimated()->parts;
    auto const part = std::find_if(parts.begin(), parts.end(), [&](editor::ComputerPart const& candidate) { return candidate.id == id; });
    if (part == parts.end()) return {};
    return std::to_string(editor::Percentages(parts)[static_cast<std::size_t>(part - parts.begin())]) + " %";
}

void ComputersPanel::NoticeReturns(std::vector<editor::Computer> const& others)
{
    for (editor::Computer const& computer : others)
    {
        auto const away = std::find(away_.begin(), away_.end(), computer.id);
        if (!Answers(computer))
        {
            if (away == away_.end()) away_.push_back(computer.id);
            continue;
        }
        if (away == away_.end()) continue;
        away_.erase(away);
        if (computer.enabled && !(session_.Estimated() && session_.Estimated()->Counts(computer.id))) ++estimateRound_;
    }
}

bool ComputersPanel::DrawPromise(ComputersContext const& context, std::vector<editor::Computer> const& others)
{
    if (session_.Heard()) NoticeReturns(others);
    std::string state = context.projectState + "\n" + std::to_string(estimateRound_);
    bool enabled = false;
    bool answers = false;
    for (editor::Computer const& computer : others)
    {
        if (!computer.enabled) continue;
        enabled = true;
        answers = answers || Answers(computer);
        // One that comes changes the answer. One that goes away for a moment does not make it measured again.
        if (Answers(computer) && std::find(counted_.begin(), counted_.end(), computer.id) == counted_.end()) counted_.push_back(computer.id);
        bool const counted = std::find(counted_.begin(), counted_.end(), computer.id) != counted_.end();
        state += "\n" + computer.id + " " + std::to_string(computer.threads) + (counted ? " there" : "");
    }
    if (!enabled) return false;
    if (context.lacksRandomKey)
    {
        StatusLine(editor::Health::Watch, "This project cannot share its trainings yet.");
        HelpMark("To be shared, each environment must draw its own random numbers: the result then does not depend on which computer plays it.\n\n"
                 "This adds \"random\": \"per_environment\" to training.json. The next training learns as well, but not with exactly the same "
                 "numbers as before. Ctrl+Z on the Training page takes it back, until that training has started.");
        ContinueLine(ImGui::CalcTextSize("Make it shareable").x + ImGui::GetStyle().FramePadding.x * 2.F);
        ImGui::BeginDisabled(!context.idle);
        bool const agreed = ImGui::Button("Make it shareable");
        hotspots_.randomKey = LastItemCenter();
        ImGui::EndDisabled();
        return agreed;
    }
    if (!session_.Heard())
    {
        if (session_.Seen().problem.empty()) ImGui::TextColored(MutedText, "Looking for the other computers...");
        return false;
    }
    if (!answers)
    {
        ImGui::TextColored(MutedText, "No other computer answers: the work stays on this one.");
        return false;
    }
    if (context.idle) session_.Estimate(context.project, state);
    if (std::optional<editor::ComputersEstimate> const& estimate = session_.Estimated())
    {
        editor::Health const health = !estimate->refused.empty() ? editor::Health::Watch
            : estimate->speedup >= editor::WorthwhileSpeedup     ? editor::Health::Good
                                                                 : editor::Health::Unknown;
        StatusLine(health, estimate->Headline().c_str());
        if (std::string const reasons = estimate->Reasons(); !reasons.empty()) HelpMark(reasons.c_str());
    }
    else if (!session_.EstimateProblem().empty()) MutedWrapped(("The gain could not be measured. " + session_.EstimateProblem()).c_str());
    else if (!session_.EstimateWaits().empty()) StatusLine(editor::Health::Watch, session_.EstimateWaits().c_str());
    else if (session_.Estimating()) ImGui::TextColored(MutedText, "Measuring what they bring...");
    return false;
}

void ComputersPanel::AskToAdd()
{
    if (session_.Requested() != nullptr) return;
    std::string const code = editor::TypedCode(code_.data());
    if (code.size() != editor::PairingCodeLength)
    {
        addProblem_ = "A code has " + std::to_string(editor::PairingCodeLength) + " letters and digits: " + std::to_string(code.size()) + " typed.";
        codeFocus_ = true;
        return;
    }
    addProblem_.clear();
    session_.Request({"add", code});
}

void ComputersPanel::DrawAddWindow()
{
    float const em = ImGui::GetFontSize();
    float const width = std::min(em * AddWindowWidthInEms, ImGui::GetMainViewport()->WorkSize.x * 0.9F);
    ImGui::SetNextWindowSizeConstraints(ImVec2(width, 0.F), ImVec2(width, ImGui::GetMainViewport()->WorkSize.y * 0.9F));
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5F, 0.5F));
    if (!ImGui::BeginPopupModal(AddWindow, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    watching_ = true;
    ImGui::TextWrapped("On the other computer, install PPOStudio too and start ppokit-worker. Type the code it shows.");
    ImGui::Spacing();
    DrawFound();
    ImGui::Spacing();
    bool const adding = session_.Requested() != nullptr && session_.Requested()->front() == "add";
    ImGui::BeginDisabled(adding);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted("Code");
    ImGui::SameLine();
    ImGui::SetNextItemWidth(em * CodeWidthInEms);
    if (std::exchange(codeFocus_, false)) ImGui::SetKeyboardFocusHere();
    bool const entered = ImGui::InputTextWithHint("##code", "XXXX-XXXX-XXXX-XXXX", code_.data(), code_.size(),
        ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CharsUppercase);
    ImGui::SameLine();
    bool const clicked = AccentButton("Add");
    hotspots_.confirmAdd = LastItemCenter();
    ImGui::EndDisabled();
    ImGui::SameLine();
    bool const cancelled = ImGui::Button("Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    if ((entered || clicked) && !adding) AskToAdd();
    if (adding) ImGui::TextColored(MutedText, "Asking the other computer...");
    if (!addProblem_.empty()) StatusLine(editor::Health::Watch, "Not added.", addProblem_.c_str());
    ImGui::Spacing();
    if (ImGui::TextLink("It does not appear")) notShown_ = !notShown_;
    hotspots_.notShown = LastItemCenter();
    if (notShown_) DrawNotShown();
    if (added_ || cancelled)
    {
        if (cancelled && adding) session_.CancelRequests();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void ComputersPanel::DrawFound()
{
    bool found = false;
    for (editor::Computer const& computer : session_.Seen().computers)
    {
        if (computer.added && computer.state != editor::ComputerState::CodeChanged) continue;
        found = true;
        ImGui::PushID(computer.id.c_str());
        NameWithDot(computer.state == editor::ComputerState::NotAdded ? editor::ComputerDot::Green : computer.Dot(), computer.name, computer.StateText());
        ImGui::SameLine();
        ImGui::TextColored(MutedText, "%s", computer.state == editor::ComputerState::NotAdded ? "found" : computer.StateText().c_str());
        ImGui::PopID();
    }
    if (!session_.Seen().problem.empty()) StatusLine(editor::Health::Watch, "The other computers cannot be seen.", session_.Seen().problem.c_str());
    else if (!found) ImGui::TextColored(MutedText, "Looking for computers...");
}

void ComputersPanel::DrawNotShown()
{
    ImGui::Bullet();
    ImGui::TextWrapped("Both computers must be on the same network, at home or at work.");
    ImGui::Bullet();
#if defined(_WIN32)
    ImGui::TextWrapped("If Windows asks about ppokit-run on this computer, allow it on private networks.");
#else
    ImGui::TextWrapped("If this computer has a firewall, let ports 47810 to 47813 through, TCP and UDP.");
#endif
    std::vector<std::string> const& addresses = session_.Seen().addresses;
    if (addresses.empty()) return;
    ImGui::Bullet();
    ImGui::TextWrapped("Still nothing? On the other computer, choose Connect by address (or start ppokit-worker --connect), with this one:");
    ImGui::Indent();
    for (std::string const& address : addresses)
    {
        ImGui::TextUnformatted(address.c_str());
        ImGui::SameLine();
        ImGui::PushID(address.c_str());
        CopyLink("Copy", address);
        ImGui::PopID();
    }
    ImGui::Unindent();
}

} // namespace ppokit::studio
