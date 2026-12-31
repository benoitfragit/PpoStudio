// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief The name of a new project and the folder it is created in: two fields, checked while they are typed.
 */
#pragma once

#include <imgui.h>

#include <array>
#include <filesystem>
#include <string>

namespace ppokit::studio {

class ProjectPlace final
{
public:
    /** @param parent Folder proposed; empty for the current one. */
    explicit ProjectPlace(std::filesystem::path const& parent = {});

    /** @brief Fills both fields, as typing them does. */
    void Fill(std::string const& name, std::filesystem::path const& parent);
    /** @brief Forgets the name: the project now exists, the next one needs another. */
    void ForgetName() noexcept { name_[0] = '\0'; }
    /** @brief Gives the keyboard to the name at the next frame. */
    void Focus() noexcept { focus_ = true; }

    /** @brief The name the project will have ("My Game" gives my_game); empty while nothing usable is typed. */
    std::string Name() const;
    /** @brief The folder it is created in; empty while none is typed. */
    std::filesystem::path Parent() const;
    /** @brief What keeps the project from being created, as a short instruction; empty when nothing does. */
    std::string Problem() const;

    /**
     * @brief Draws the two fields.
     * @return True when Enter was pressed in one of them.
     */
    bool Draw();
    /** @brief Middle of the Folder field drawn last, in screen coordinates. */
    ImVec2 LocationCenter() const noexcept { return locationCenter_; }

private:
    /** @brief Whether the folder of that project already exists and is not empty: nothing would be written. */
    bool Taken() const;
    /** @brief Beside the name, while it is typed: the rule it breaks, or the name it will have. */
    void DrawRemark() const;

    std::array<char, 64> name_{};
    std::array<char, 512> location_{};
    ImVec2 locationCenter_{-1.F, -1.F};
    bool focus_ = false;
};

} // namespace ppokit::studio
