// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/editor/training_lock.cpp
 * @brief Reads the writer lock of a training folder (documented in the header).
 */
#include "ppokit/editor/training_lock.hpp"

#include "ppokit/runtime/writer_lock.hpp"

#include <exception>
#include <system_error>

namespace ppokit::editor {

TrainingLock ReadTrainingLock(std::filesystem::path const& journal)
{
    std::error_code error;
    std::filesystem::path const file = std::filesystem::absolute(journal, error);
    if (error || !std::filesystem::exists(file.parent_path() / runtime::WriterLockFileName, error))
    {
        return TrainingLock::None;
    }
    try
    {
        runtime::WriterLock const probe({file});
        return TrainingLock::Free;
    }
    catch (runtime::WriterLockHeld const&)
    {
        return TrainingLock::Held;
    }
    catch (std::exception const&)
    {
        return TrainingLock::None;
    }
}

} // namespace ppokit::editor
