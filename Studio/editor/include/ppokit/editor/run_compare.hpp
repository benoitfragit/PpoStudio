#pragma once

#include "ppokit/editor/run_series.hpp"

namespace ppokit::editor {

struct ComparisonCurve final
{
    Series a, b;
};

struct RunComparison final
{
    bool comparable = false;
    std::vector<std::string> messages;
    std::vector<ComparisonCurve> curves;
};

RunComparison CompareRuns(runtime::RunLog const& a, runtime::RunLog const& b,
    std::filesystem::path const& checkpointsA, std::filesystem::path const& checkpointsB, std::string const& suite);

} // namespace ppokit::editor
