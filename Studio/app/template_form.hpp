// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief "From a template": a project that already trains, chosen among a few small games.
 */
#pragma once

#include "project_place.hpp"

#include <imgui.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace ppokit::studio {

/** @brief The project a template form asks for. */
struct TemplateProject final
{
    std::string name;
    /** @brief The folder it is created in. */
    std::filesystem::path parent;
    /** @brief Name of the template (tools::ProjectTemplates). */
    std::string projectTemplate;
};

class TemplateForm final
{
public:
    /** @param projects Folder proposed for the project; empty for the current one. */
    explicit TemplateForm(std::filesystem::path const& projects = {});

    /** @brief The form opens: the name is typed first. */
    void Open() noexcept { place_.Focus(); }
    /** @brief The project now exists: the next one needs another name. */
    void ForgetName() noexcept { place_.ForgetName(); }
    /** @brief Fills the name and the folder, as typing them does. */
    void Fill(std::string const& name, std::filesystem::path const& parent) { place_.Fill(name, parent); }

    /**
     * @brief Selects a template, as a click on its card does.
     * @return False, and nothing changes, when no template has this name.
     */
    bool Choose(std::string const& name);
    /** @brief Name of the template selected: the default one until a card is chosen. */
    std::string const& Chosen() const;

    /** @brief The project the form describes; nothing while its name or its folder cannot be used. */
    std::optional<TemplateProject> Project() const;

    /** @brief What the user asked of the form in this frame. */
    enum class Answer
    {
        None,
        /** @brief Create the project (Project). */
        Create,
        Cancel,
    };
    Answer Draw(float width);
    /** @brief Height of the form, in pixels, to center it in the window. */
    float Height() const;

    /** @brief Middle of each card drawn last, in tools::ProjectTemplates() order. */
    std::vector<ImVec2> const& CardCenters() const noexcept { return cardCenters_; }
    /** @brief Middle of the Folder field drawn last. */
    ImVec2 LocationCenter() const noexcept { return place_.LocationCenter(); }

private:
    void DrawCards(float width);

    ProjectPlace place_;
    /** @brief Position in tools::ProjectTemplates() of the card selected. */
    std::size_t template_ = 0;
    std::vector<ImVec2> cardCenters_;
};

} // namespace ppokit::studio
