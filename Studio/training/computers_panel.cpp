// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the computers that share the work (computers_panel.hpp).
 */
#include "computers_panel.hpp"

#include "card.hpp"
#include "form_panel.hpp"
#include "launch_settings.hpp"
#include "step_field.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/editor/number_text.hpp"

#include <algorithm>
#include <cstdio>
#include <iterator>
#include <string_view>
#include <thread>
#include <utility>

namespace ppokit::studio {
namespace {

constexpr char AddWindow[] = "Add a computer";
/** @brief The dialogs of one computer are named after it: their identifiers do not change with the name. */
constexpr char DetailsWindow[] = "###computer-details";
constexpr char RemovalWindow[] = "###computer-removal";
/** @brief Columns of the dialogs. */
constexpr SettingsColumns DialogColumns{7.5F, 15.F};
constexpr float DotInEms = 0.55F;
/** @brief Room of the name of a computer before its state, in font sizes. */
constexpr float NameWidthInEms = 9.F;
constexpr double MostThreads = 65535.;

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

/** @brief The first words of what is said of a computer, "Not there" for one that is off: why and what to do are in their tooltip. */
std::string FirstWords(std::string const& text)
{
    return text.substr(0, text.find_first_of(":\n"));
}

/** @brief One more row under a computer: no name, the cursor where the values are. */
void NextLine()
{
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(ImGui::TableGetColumnCount() == 1 ? 0 : 1);
}

std::string ThreadsText(std::size_t threads)
{
    return threads == 0 ? std::string() : editor::CountText(threads, "thread");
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
            continue;
        }
        problem_ = answer->done ? std::string() : answer->text;
        // "PC-Salon: 0.31 ms round trip, ...": its dialog already says which computer it is.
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
    (void)session_.OthersEnabled(); // Reads the list again while no program watches them.
    std::vector<editor::Computer> const others = session_.Seen().Added();
    watching_ = watching_ || !others.empty();
    bool agreed = false;
    if (BeginSettings("lines", LaunchColumns))
    {
        agreed = DrawLines(context, others);
        EndSettings();
    }
    DrawDetails(others);
    DrawRemoval(others);
    DrawAddWindow();
    opening_ = Dialog::None;
    ImGui::PopID();
    return agreed;
}

bool ComputersPanel::DrawLines(ComputersContext const& context, std::vector<editor::Computer> const& others)
{
    SettingLabel("Computers", "Other computers of your network can play a part of the episodes. The learning, the project and the agents stay on "
                              "this one.");
    DrawHere(others.empty());
    for (std::size_t position = 0; position < others.size(); ++position)
    {
        editor::Computer const& computer = others[position];
        ImGui::PushID(computer.id.c_str());
        NextLine();
        bool const helps = std::find(context.helping.begin(), context.helping.end(), computer.id) != context.helping.end();
        DrawLine(computer, position, helps || session_.Estimating());
        ImGui::PopID();
    }
    bool agreed = false;
    if (!others.empty())
    {
        NextLine();
        if (!session_.Seen().problem.empty())
            StatusLine(editor::Health::Watch, "The other computers cannot be seen.", session_.Seen().problem.c_str());
        if (!problem_.empty()) StatusLine(editor::Health::Watch, "Nothing was changed.", problem_.c_str());
        agreed = DrawPromise(context, others);
    }
    NextLine();
    if (IconLabelButton(AddWindow, StudioIcon::New, "Let another computer help this one.")) opening_ = Dialog::Add;
    hotspots_.add = ItemCenter();
    return agreed;
}

void ComputersPanel::DrawHere(bool alone)
{
    // Under the boxes of the others there is none: this computer always plays.
    if (!alone)
    {
        ImGui::Dummy(ImVec2(ImGui::GetFrameHeight(), ImGui::GetFrameHeight()));
        ImGui::SameLine();
    }
    float const left = ImGui::GetCursorPosX();
    NameWithDot(editor::ComputerDot::Green, "This computer", "It plays its part of the episodes, and does all the learning.");
    if (alone) return;
    ImGui::SameLine(left + ImGui::GetFontSize() * NameWidthInEms);
    ImGui::AlignTextToFramePadding();
    static std::string const threads = ThreadsText(std::thread::hardware_concurrency()); // Once: the system reads a file.
    std::string const part = PartOf({});
    FaintLine((threads + (part.empty() ? part : ", " + part)).c_str());
}

void ComputersPanel::DrawLine(editor::Computer const& computer, std::size_t position, bool helpsHere)
{
    bool enabled = computer.enabled;
    if (ImGui::Checkbox("##use", &enabled))
    {
        session_.Request({enabled ? "enable" : "disable", computer.id});
        if (enabled && session_.Estimated() && !session_.Estimated()->Counts(computer.id)) ++estimateRound_;
    }
    if (position == 0) hotspots_.use = ItemCenter();
    ItemTooltip("Unchecked, this computer is left alone. It stays in the list.");
    ImGui::SameLine();
    float const left = ImGui::GetCursorPosX();
    bool const helping = helpsHere && computer.state == editor::ComputerState::Busy;
    if (!computer.enabled) NameWithDot(editor::ComputerDot::Grey, computer.name, "Not used by the trainings.");
    else if (helping) NameWithDot(editor::ComputerDot::Green, computer.name, "It is helping you now.");
    else NameWithDot(computer.Dot(), computer.name, computer.StateText());
    ContinueLine(ImGui::GetFontSize());
    ImGui::SetCursorPosX(std::max(ImGui::GetCursorPosX(), left + ImGui::GetFontSize() * NameWidthInEms));
    ImGui::AlignTextToFramePadding();
    std::string state = ThreadsText(computer.UsedThreads());
    if (!computer.enabled) state = "not used";
    else if (!Answers(computer)) state = FirstWords(computer.StateText());
    else if (std::string const part = PartOf(computer.id); !part.empty()) state += ", " + part;
    float const room = ImGui::GetContentRegionAvail().x;
    bool const whole = ImGui::CalcTextSize(state.c_str()).x <= room;
    TrimmedText(state.c_str(), room, FaintText);
    if (whole && computer.enabled) ItemTooltip(computer.StateText().c_str());
    SettingState(SettingMark::None);
    if (IconButton("details", StudioIcon::Edit, "Its name, its threads, its connection"))
    {
        opening_ = Dialog::Details;
        chosen_ = computer.id;
        std::snprintf(name_.data(), name_.size(), "%s", computer.name.c_str());
        threads_ = static_cast<int>(computer.threads);
        measure_.clear();
        problem_.clear();
    }
    if (position == 0) hotspots_.details = ItemCenter();
    ImGui::SameLine(0.F, 0.F);
    if (IconButton("remove", StudioIcon::Remove, "Remove it from the list"))
    {
        opening_ = Dialog::Removal;
        chosen_ = computer.id;
    }
    if (position == 0) hotspots_.remove = ItemCenter();
}

void ComputersPanel::DrawDetails(std::vector<editor::Computer> const& others)
{
    if (opening_ == Dialog::Details) OpenDialog(DetailsWindow);
    auto const computer = std::find_if(others.begin(), others.end(), [&](editor::Computer const& other) { return other.id == chosen_; });
    bool const there = computer != others.end();
    if (!BeginDialog(((there ? computer->name : std::string()) + DetailsWindow).c_str())) return;
    if (there && BeginSettings("details", DialogColumns))
    {
        SettingLabel("Name", nullptr);
        ImGui::InputText("##name", name_.data(), name_.size());
        SettingState(SettingMark::None);
        DrawThreads(*computer);
        DrawConnection(*computer);
        EndSettings();
    }
    FormAnswer const answer = FormButtons({"Save", StudioIcon::Save, nullptr, name_[0] != '\0'});
    if (there && answer == FormAnswer::Accept)
    {
        if (computer->name != name_.data()) session_.Request({"rename", computer->id, name_.data()});
        if (static_cast<int>(computer->threads) != threads_) session_.Request({"threads", computer->id, threads_ == 0 ? "all" : std::to_string(threads_)});
    }
    if (!there || answer != FormAnswer::None) CloseDialog();
    EndDialog();
}

void ComputersPanel::DrawThreads(editor::Computer const& computer)
{
    SettingLabel("Threads", "Uncheck All to keep a part of that computer for the person who uses it.");
    float const left = ImGui::GetCursorPosX();
    bool all = threads_ == 0;
    if (ImGui::Checkbox("All", &all)) threads_ = all ? 0 : static_cast<int>(std::max<std::size_t>(1, computer.offeredThreads / 2));
    if (!all)
    {
        ImGui::SameLine();
        ImGui::SetNextItemWidth(left + SettingFieldWidth() - ImGui::GetCursorPosX());
        double threads = std::max(1, threads_);
        StepField("##threads", threads, {1., computer.offeredThreads == 0 ? MostThreads : static_cast<double>(computer.offeredThreads), NumberStep::One, true});
        threads_ = static_cast<int>(threads);
    }
    SettingState(SettingMark::None);
}

void ComputersPanel::DrawConnection(editor::Computer const& computer)
{
    SettingLabel("Connection", "How fast this computer and that one talk to each other.");
    std::vector<std::string> const* const requested = session_.Requested();
    bool const testing = requested != nullptr && requested->front() == "test";
    ImGui::BeginDisabled(testing || !Answers(computer));
    if (ImGui::Button(testing ? "Testing...###test" : "Test###test"))
    {
        measure_.clear();
        session_.Request({"test", computer.id});
    }
    ImGui::EndDisabled();
    if (!measure_.empty()) MutedWrapped(measure_.c_str());
    SettingState(SettingMark::None);
    if (computer.address.empty()) return;
    SettingLabel("Address", nullptr);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted(computer.address.c_str());
    MutedWrapped(("PPOStudio " + computer.version + " (" + computer.variant + ")").c_str());
    SettingState(SettingMark::None);
}

void ComputersPanel::DrawRemoval(std::vector<editor::Computer> const& others)
{
    if (opening_ == Dialog::Removal) OpenDialog(RemovalWindow);
    auto const computer = std::find_if(others.begin(), others.end(), [&](editor::Computer const& other) { return other.id == chosen_; });
    bool const there = computer != others.end();
    if (!BeginDialog(((there ? "Remove " + computer->name + "?" : std::string()) + RemovalWindow).c_str())) return;
    ImGui::TextWrapped("Its code is needed to add it again.");
    FormAnswer const answer = FormButtons({"Remove", StudioIcon::Remove});
    hotspots_.confirmRemove = FormButtonCenter(FormAnswer::Accept);
    if (there && answer == FormAnswer::Accept) session_.Request({"remove", chosen_});
    if (!there || answer != FormAnswer::None) CloseDialog();
    EndDialog();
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
        hotspots_.randomKey = ItemCenter();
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
    if (opening_ == Dialog::Add)
    {
        code_.fill('\0');
        addProblem_.clear();
        added_ = false;
        notShown_ = false;
        codeFocus_ = true;
        OpenDialog(AddWindow);
    }
    if (!BeginDialog(AddWindow)) return;
    watching_ = true;
    ImGui::TextWrapped("On the other computer, install PPOStudio too and start ppokit-worker. Type the code it shows.");
    ImGui::Spacing();
    DrawFound();
    ImGui::Spacing();
    bool const adding = session_.Requested() != nullptr && session_.Requested()->front() == "add";
    if (BeginSettings("code", DialogColumns))
    {
        SettingLabel("Code", nullptr);
        ImGui::BeginDisabled(adding);
        if (std::exchange(codeFocus_, false)) ImGui::SetKeyboardFocusHere();
        ImGui::InputTextWithHint("##code", "XXXX-XXXX-XXXX-XXXX", code_.data(), code_.size(), ImGuiInputTextFlags_CharsUppercase);
        ImGui::EndDisabled();
        SettingState(SettingMark::None);
        EndSettings();
    }
    if (adding) ImGui::TextColored(MutedText, "Asking the other computer...");
    if (!addProblem_.empty()) StatusLine(editor::Health::Watch, "Not added.", addProblem_.c_str());
    FoldLine("It does not appear", nullptr, notShown_);
    hotspots_.notShown = ItemCenter();
    if (notShown_) DrawNotShown();
    FormAnswer const answer = FormButtons({"Add", StudioIcon::New, nullptr, !adding});
    hotspots_.confirmAdd = FormButtonCenter(FormAnswer::Accept);
    if (answer == FormAnswer::Accept) AskToAdd();
    if (answer == FormAnswer::Cancel && adding) session_.CancelRequests();
    if (added_ || answer == FormAnswer::Cancel) CloseDialog();
    EndDialog();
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
