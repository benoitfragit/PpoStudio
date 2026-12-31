// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Drawing of the "From a template" form.
 */
#include "template_form.hpp"

#include "form_panel.hpp"
#include "studio_icons.hpp"
#include "studio_theme.hpp"
#include "view_layout.hpp"

#include "ppokit/tools/scaffold.hpp"

#include <algorithm>

namespace ppokit::studio {
namespace {

/** @brief Height of a card, and its narrowest width, in font sizes. */
constexpr float CardHeightInEms = 6.4F;
constexpr float SmallestCardInEms = 5.F;
/** @brief Lines of the form under the cards: what the template is, the name and the folder. */
constexpr float LinesUnderCards = 3.F;

/** @brief The picture of a template; the usual cards for one this studio does not know. */
StudioIcon IconOf(std::string const& name)
{
    if (name == "reach") return StudioIcon::Target;
    if (name == "pong") return StudioIcon::Paddle;
    if (name == "team") return StudioIcon::Team;
    if (name == "memory") return StudioIcon::Memory;
    return StudioIcon::Template;
}

} // namespace

TemplateForm::TemplateForm(std::filesystem::path const& projects) : place_(projects)
{
}

bool TemplateForm::Choose(std::string const& name)
{
    tools::ProjectTemplate const* const chosen = tools::FindProjectTemplate(name);
    if (chosen == nullptr) return false;
    template_ = static_cast<std::size_t>(chosen - tools::ProjectTemplates().data());
    return true;
}

std::string const& TemplateForm::Chosen() const
{
    return tools::ProjectTemplates()[template_].name;
}

std::optional<TemplateProject> TemplateForm::Project() const
{
    if (!place_.Problem().empty()) return std::nullopt;
    return TemplateProject{place_.Name(), place_.Parent(), Chosen()};
}

/** @brief The templates on one line, the one chosen outlined: a click chooses another. */
void TemplateForm::DrawCards(float width)
{
    std::vector<tools::ProjectTemplate> const& templates = tools::ProjectTemplates();
    float const em = ImGui::GetFontSize();
    float const gap = ImGui::GetStyle().ItemSpacing.x;
    float const card = (width - gap * static_cast<float>(templates.size() - 1)) / static_cast<float>(templates.size());
    ImVec2 const size(std::max(card, em * SmallestCardInEms), em * CardHeightInEms);
    cardCenters_.clear();
    for (std::size_t index = 0; index < templates.size(); ++index)
    {
        if (index != 0) ImGui::SameLine(0.F, gap);
        tools::ProjectTemplate const& known = templates[index];
        if (IconTile(known.title.c_str(), IconOf(known.name), known.summary.c_str(), size, index == template_)) Choose(known.name);
        cardCenters_.push_back(ItemCenter());
    }
}

float TemplateForm::Height() const
{
    return FormFrameHeight() + ImGui::GetFontSize() * CardHeightInEms + ImGui::GetFrameHeightWithSpacing() * LinesUnderCards;
}

TemplateForm::Answer TemplateForm::Draw(float width)
{
    BeginForm("template", "From a template", width);
    DrawCards(ImGui::GetContentRegionAvail().x);
    MutedWrapped(tools::ProjectTemplates()[template_].teaches.c_str());
    ImGui::Spacing();
    bool const entered = place_.Draw();
    std::string const problem = place_.Problem();
    FormAnswer const answer = FormButtons({"Create", StudioIcon::New,
        problem.empty() ? "Write the project and open it." : problem.c_str(), problem.empty()});
    EndForm();
    if (answer == FormAnswer::Cancel) return Answer::Cancel;
    return entered || answer == FormAnswer::Accept ? Answer::Create : Answer::None;
}

} // namespace ppokit::studio
