#pragma once

#include <cstdint>
#include <string>

namespace ppokit::schema {
struct Project;
}

namespace ppokit::tools {

/** One audit observation or the reason no recording could be used. */
std::string AssistantXray(schema::Project const& project, std::uint64_t lastUpdate,
    std::string const& requiredSuite);

} // namespace ppokit::tools
