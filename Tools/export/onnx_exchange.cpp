// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include "onnx_exchange.hpp"

#include "onnx_codec.hpp"
#include "policy_export_companions.hpp"
#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/atomic_file.hpp"
#include "ppokit/artifacts/sha256.hpp"

#include <fstream>
#include <stdexcept>

namespace ppokit::tools::onnx {
namespace {
namespace fs = std::filesystem;

// Keep the exact snapshot read by the native learner private. This also avoids
// mixing two generations if training publishes a new policy during export.
class Stage final
{
public:
    explicit Stage(fs::path const& output)
    {
        if (fs::symlink_status(output).type() != fs::file_type::not_found)
            throw PolicyExportError(output.u8string() + " exists. Choose another file name.");
        auto const parent = fs::absolute(output).parent_path();
        fs::create_directories(parent);
        folder_ = artifacts::detail::UniqueTemporaryPath(parent / ".ppokit-onnx", ".tmp");
        if (!fs::create_directory(folder_)) throw PolicyExportError("Cannot create the ONNX staging directory.");
    }

    Stage(Stage const&) = delete;
    Stage& operator=(Stage const&) = delete;

    ~Stage()
    {
        std::error_code ignored;
        fs::remove_all(folder_, ignored);
    }

    fs::path Policy() const { return folder_ / "policy.ppokit"; }
    fs::path ModelFile() const { return folder_ / "model.onnx"; }

    static void Publish(fs::path const& file, fs::path const& destination)
    {
        // An exclusive create, even if a different writer won the race after the check.
        std::error_code error;
        fs::create_hard_link(file, destination, error);
        if (error) throw PolicyExportError("Cannot save " + destination.u8string() + ": " + error.message()
            + ". Choose an unused name on a local disk that supports hard links.");
    }

private:
    fs::path folder_;
};

std::string ReadFile(fs::path const& path)
{
    if (!fs::is_regular_file(path)) throw PolicyExportError("Choose an existing file: " + path.u8string());
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    std::streamoff const size = in.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(MaximumFileBytes))
        throw PolicyExportError("Expected a readable, non-empty file up to 128 MiB: " + path.u8string());
    std::string bytes(static_cast<std::size_t>(size), '\0');
    in.seekg(0);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(size)) || in.peek() != std::char_traits<char>::eof())
        throw PolicyExportError("File changed or unreadable. Retry with a saved snapshot: " + path.u8string());
    return bytes;
}

void WriteFile(fs::path const& path, std::string_view bytes)
{
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw PolicyExportError("Could not write " + path.u8string() + ". Check available space.");
}

std::string LoadActor(PolicyExportSetup const& setup, bool encodeGraph)
{
    if (!setup.task || !setup.graphs) throw PolicyExportError("ONNX needs a project task and networks.");
    if (artifacts::ReadArtifactHeader(setup.policyFile).kind != artifacts::ArtifactKind::Policy)
        throw PolicyExportError("ONNX needs a policy file (policy.ppokit). Choose the actor saved beside the training checkpoint.");
    auto const unsupported = UnsupportedExportBlocks(setup.graphs->actor);
    if (!unsupported.empty()) throw PolicyExportError("ONNX cannot export actor component " + unsupported.front() + ".");
    std::string graph;
    detail::WithLoadedPolicy(setup, [&](PolicyExportModel const& model, detail::Decide const&) {
        if (encodeGraph) graph = EncodeGraph(BuildActor(model));
    });
    return graph;
}

} // namespace

std::string Export(PolicyExportSetup setup, fs::path const& output, std::string_view expectedDigest)
{
    auto const policy = ReadFile(setup.policyFile);
    if (!expectedDigest.empty() && artifacts::Sha256Hex(policy) != expectedDigest)
        throw PolicyExportError("The selected policy changed. Retry or select a stable snapshot.");
    Stage const stage(output);
    setup.policyFile = stage.Policy();
    WriteFile(setup.policyFile, policy);
    auto const graph = LoadActor(setup, true);
    WriteFile(stage.ModelFile(), EncodeModel(graph, policy, *setup.task));
    Stage::Publish(stage.ModelFile(), output);
    return "ONNX opset 17. Feed one raw observation per agent. Check status = 0 before using action.";
}

std::string Import(PolicyExportSetup setup, fs::path const& input, fs::path const& output)
{
    auto const bytes = ReadFile(input);
    Model const model = ReadModel(bytes);
    Stage const stage(output);
    setup.policyFile = stage.Policy();
    std::string report;
    if (!model.policy.empty())
    {
        WriteFile(setup.policyFile, model.policy);
        // Always load the policy against this project. Only a matching generator
        // can reproduce the wire bytes. Pre-release exports lack a graph digest
        // and must still pass the original byte comparison.
        bool const compare = !model.generator || model.generator == GraphGenerator;
        auto const graph = LoadActor(setup, compare);
        if (compare && graph != model.graph)
            throw PolicyExportError("The ONNX graph no longer matches the saved policy. Import the original export.");
        if (model.generator && (model.observations != ObservationMetadata(*setup.task)
            || model.actions != ActionMetadata(*setup.task)))
            throw PolicyExportError("The ONNX input or action descriptions do not match this project.");
        report = "Restored the original policy byte for byte. LATEST and BEST are unchanged.";
    }
    else
    {
        report = ImportExternal(ReadExternalGraph(model.graph), setup, setup.policyFile);
        // A tensor of binary floats may expand several times in the native text format.
        if (fs::file_size(setup.policyFile) > MaximumFileBytes)
            throw PolicyExportError("The converted policy exceeds 128 MiB. Choose a smaller model.");
        (void)LoadActor(setup, true); // Make sure this project can load the newly written policy.
    }
    Stage::Publish(setup.policyFile, output);
    return report;
}

} // namespace ppokit::tools::onnx
