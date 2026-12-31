// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Writes the constants-only C++ layout header of a task.
 * @details The output is deterministic (same schema, same bytes), documented and
 * formatted like hand-written code, because example authors read it to find offsets.
 */
#include "ppokit/schema/task_codegen.hpp"

#include "code_writer.hpp"
#include "json_validation.hpp"

#include <cctype>
#include <cstdio>
#include <set>
#include <sstream>
#include <vector>

namespace ppokit::schema {
namespace {

using detail::CodeWriter;
using detail::DoubleLiteral;
using detail::Quoted;

/** @brief Names used by the generated structs themselves; groups may not take them. */
std::set<std::string> const ReservedMemberNames{"Size", "Slot", "SlotNames", "Component", "ComponentNames",
    "Channel", "Count", "Names", "Labels", "DefaultWeights"};

std::string HexLiteral(std::uint64_t value)
{
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "0x%016llxULL", static_cast<unsigned long long>(value));
    return buffer;
}

[[noreturn]] void FailName(std::string const& name, std::string const& context)
{
    throw SchemaError(context + "." + name + ": '" + ToPascalCase(name) + "' is not a valid C++ name, rename it");
}

/** @brief `name` in PascalCase; fails when that is not a name C++ accepts, as "_1" gives "1". */
std::string PascalName(std::string const& name, std::string const& context)
{
    std::string pascal = ToPascalCase(name);
    // NULL is a macro of the headers a layout includes. RequireNewProjectNames knows those of the others.
    if (!detail::IsIdentifier(pascal) || pascal == "NULL") FailName(name, context);
    return pascal;
}

/** @brief True for a macro of the standard headers, on Linux or on Windows. Those with a '_' are not here: PascalCase has none. */
bool IsStandardMacro(std::string const& pascal)
{
    static std::set<std::string> const macros{"BUFSIZ", "DOMAIN", "EOF", "INFINITY", "MAXFLOAT", "NAN", "NDEBUG", "NULL",
        "OVERFLOW", "PLOSS", "SING", "SNAN", "TLOSS", "UNDERFLOW", "WEOF",
        // The errors of <cerrno>, which <string> includes.
        "E2BIG", "EACCES", "EADDRINUSE", "EADDRNOTAVAIL", "EAFNOSUPPORT", "EAGAIN", "EALREADY", "EBADF", "EBADMSG", "EBUSY",
        "ECANCELED", "ECHILD", "ECONNABORTED", "ECONNREFUSED", "ECONNRESET", "EDEADLK", "EDESTADDRREQ", "EDOM", "EEXIST",
        "EFAULT", "EFBIG", "EHOSTUNREACH", "EIDRM", "EILSEQ", "EINPROGRESS", "EINTR", "EINVAL", "EIO", "EISCONN", "EISDIR",
        "ELOOP", "EMFILE", "EMLINK", "EMSGSIZE", "ENAMETOOLONG", "ENETDOWN", "ENETRESET", "ENETUNREACH", "ENFILE", "ENOBUFS",
        "ENODATA", "ENODEV", "ENOENT", "ENOEXEC", "ENOLCK", "ENOLINK", "ENOMEM", "ENOMSG", "ENOPROTOOPT", "ENOSPC", "ENOSR",
        "ENOSTR", "ENOSYS", "ENOTCONN", "ENOTDIR", "ENOTEMPTY", "ENOTRECOVERABLE", "ENOTSOCK", "ENOTSUP", "ENOTTY", "ENXIO",
        "EOPNOTSUPP", "EOVERFLOW", "EOWNERDEAD", "EPERM", "EPIPE", "EPROTO", "EPROTONOSUPPORT", "EPROTOTYPE", "ERANGE",
        "EROFS", "ESPIPE", "ESRCH", "ETIME", "ETIMEDOUT", "ETXTBSY", "EWOULDBLOCK", "EXDEV"};
    return macros.count(pascal) != 0;
}

/** @brief Converts names to PascalCase enumerators and rejects collisions, with the names `taken` too. */
std::vector<std::string> UniquePascalNames(std::vector<std::string> const& names, std::string const& context,
    std::set<std::string> const& taken = {})
{
    std::vector<std::string> converted;
    std::set<std::string> seen;
    for (auto const& name : names)
    {
        std::string pascal = PascalName(name, context);
        if (taken.count(pascal) != 0)
        {
            throw SchemaError(context + "." + name + ": the name '" + pascal + "' is reserved, rename it");
        }
        if (!seen.insert(pascal).second)
        {
            throw SchemaError(context + ": names collide once converted to C++ ('" + pascal + "')");
        }
        converted.push_back(std::move(pascal));
    }
    return converted;
}

/** @brief Fails when two groups give the same struct, or one the struct `owner` that holds them. */
template<typename Groups>
void RequireDistinctGroups(Groups const& groups, std::string const& context, std::string const& owner)
{
    std::vector<std::string> names;
    for (auto const& group : groups)
    {
        names.push_back(group.name);
    }
    UniquePascalNames(names, context, {owner});
}

/** @brief The name WriteEnum adds after the enumerators. */
std::set<std::string> const EnumeratorCount{"Count"};

/** @brief Writes `enum class <type> : std::size_t { A, B, Count };`. */
void WriteEnum(CodeWriter& code, std::string const& type, std::vector<std::string> const& enumerators)
{
    code.Open("enum class " + type + " : std::size_t");
    for (auto const& enumerator : enumerators)
    {
        code.Line(enumerator + ",");
    }
    code.Line("Count");
    code.Close(";");
}

/** @brief Writes `enum class <type> : std::size_t { A, B };` without a Count enumerator. */
void WriteEnumWithoutCount(CodeWriter& code, std::string const& type, std::vector<std::string> const& enumerators)
{
    code.Open("enum class " + type + " : std::size_t");
    for (auto const& enumerator : enumerators)
    {
        code.Line(enumerator + ",");
    }
    code.Close(";");
}

/** @brief Writes `static constexpr std::array<char const*, N> <name>{"a", "b"};`. */
void WriteNameArray(CodeWriter& code, std::string const& name, std::string const& count,
    std::vector<std::string> const& values)
{
    code.Open("static constexpr std::array<char const*, " + count + "> " + name);
    for (auto const& value : values)
    {
        code.Line(Quoted(value) + ",");
    }
    code.Close(";");
}

/**
 * @brief Name of the struct of a group.
 * @param members Constants and types the struct declares: C++ refuses a member named like its struct.
 */
std::string GroupStructName(std::string const& groupName, std::string const& context, std::set<std::string> const& members)
{
    std::string name = PascalName(groupName, context);
    if (ReservedMemberNames.count(name) != 0 || members.count(name) != 0)
    {
        throw SchemaError(context + "." + groupName + ": the group name '" + name + "' is reserved, rename the group");
    }
    return name;
}

void WriteInputGroup(CodeWriter& code, ObservationGroup const& group, std::string const& context)
{
    if (group.isSet)
    {
        code.Line("/** @brief Set \"" + group.name + "\": up to " + std::to_string(group.capacity) + " entities of "
            + std::to_string(group.features) + " features. */");
    }
    else
    {
        code.Line("/** @brief Group \"" + group.name + "\": " + std::to_string(group.features) + " features. */");
    }
    std::set<std::string> members{"Offset", "Size"};
    if (group.isSet)
    {
        members.insert({"Capacity", "Features"});
        if (group.maskFeature)
        {
            members.insert("MaskFeature");
        }
    }
    if (!group.featureNames.empty())
    {
        members.insert("Feature");
    }
    code.Open("struct " + GroupStructName(group.name, context, members) + " final");
    code.Line("static constexpr std::size_t Offset = " + std::to_string(group.offset) + ";");
    code.Line("static constexpr std::size_t Size = " + std::to_string(group.Size()) + ";");
    if (group.isSet)
    {
        code.Line("static constexpr std::size_t Capacity = " + std::to_string(group.capacity) + ";");
        code.Line("static constexpr std::size_t Features = " + std::to_string(group.features) + ";");
        if (group.maskFeature)
        {
            code.Line("/** @brief Feature of each entity that flags its presence. */");
            code.Line("static constexpr std::size_t MaskFeature = " + std::to_string(*group.maskFeature) + ";");
        }
    }
    if (!group.featureNames.empty())
    {
        WriteEnum(code, "Feature", UniquePascalNames(group.featureNames, context + "." + group.name, EnumeratorCount));
    }
    code.Close(";");
}

/** @brief True when every value of the layout has its own name (no set, no anonymous vector). */
bool HasNamedSlots(InputLayout const& layout) noexcept
{
    for (auto const& group : layout.groups)
    {
        if (group.isSet || group.featureNames.empty())
        {
            return false;
        }
    }
    return true;
}

void WriteInputLayout(CodeWriter& code, std::string const& structName, std::string const& description,
    InputLayout const& layout, std::string const& context)
{
    code.Line("/** @brief " + description + " */");
    RequireDistinctGroups(layout.groups, context, structName);
    code.Open("struct " + structName + " final");
    code.Line("static constexpr std::size_t Size = " + std::to_string(layout.size) + ";");
    for (auto const& group : layout.groups)
    {
        code.Line();
        WriteInputGroup(code, group, context);
    }
    if (HasNamedSlots(layout))
    {
        std::vector<std::string> names;
        for (auto const& group : layout.groups)
        {
            names.insert(names.end(), group.featureNames.begin(), group.featureNames.end());
        }
        code.Line();
        code.Line("/** @brief Every slot of the flat vector, in order. */");
        WriteEnum(code, "Slot", UniquePascalNames(names, context, EnumeratorCount));
        WriteNameArray(code, "SlotNames", "Size", names);
    }
    code.Close(";");
}

/** @brief Writes the struct of one action group: bounds and clipping for Gaussian heads, categories for categorical ones. */
void WriteActionGroup(CodeWriter& code, ActionGroup const& group)
{
    bool const gaussian = group.head == ActionHead::Gaussian;
    std::string head = "Bernoulli head (one logit per component)";
    if (gaussian)
    {
        head = "Gaussian head (one mean per component)";
    }
    else if (group.head == ActionHead::Categorical)
    {
        head = "categorical head (" + std::to_string(group.categories) + " logits per component)";
    }
    code.Line("/** @brief Group \"" + group.name + "\": " + head + ", " + std::to_string(group.Size())
        + " components. */");
    std::set<std::string> members{"Offset", "Size", "Gaussian"};
    if (gaussian)
    {
        members.insert({"LowerBound", "UpperBound", "Clipped"});
        if (group.mapping == ActionMapping::Tanh)
        {
            members.insert("Tanh");
        }
    }
    if (group.head == ActionHead::Categorical)
    {
        members.insert("Categories");
    }
    code.Open("struct " + GroupStructName(group.name, "actions", members) + " final");
    code.Line("static constexpr std::size_t Offset = " + std::to_string(group.offset) + ";");
    code.Line("static constexpr std::size_t Size = " + std::to_string(group.Size()) + ";");
    code.Line(std::string("static constexpr bool Gaussian = ") + (gaussian ? "true" : "false") + ";");
    if (gaussian)
    {
        code.Line("static constexpr double LowerBound = " + DoubleLiteral(group.lowerBound) + ";");
        code.Line("static constexpr double UpperBound = " + DoubleLiteral(group.upperBound) + ";");
        bool const clipped = group.mapping == ActionMapping::Clip;
        code.Line("/** @brief True when the sample is clipped to the bounds before use. */");
        code.Line(std::string("static constexpr bool Clipped = ") + (clipped ? "true" : "false") + ";");
        if (group.mapping == ActionMapping::Tanh)
        {
            code.Line("/** @brief The environment receives the command of \"map\": \"tanh\", already within the bounds. */");
            code.Line("static constexpr bool Tanh = true;");
        }
    }
    if (group.head == ActionHead::Categorical)
    {
        code.Line("/** @brief Choices of each component; the action holds the chosen number, from 0. */");
        code.Line("static constexpr std::size_t Categories = " + std::to_string(group.categories) + ";");
    }
    code.Close(";");
}

void WriteActions(CodeWriter& code, TaskSchema const& schema)
{
    code.Line("/** @brief Action vector: one value per component (sample, 0/1 decision or category number). */");
    RequireDistinctGroups(schema.actions, "actions", "Action");
    code.Open("struct Action final");
    code.Line("static constexpr std::size_t Size = " + std::to_string(schema.actionSize) + ";");
    std::vector<std::string> names;
    for (auto const& group : schema.actions)
    {
        code.Line();
        WriteActionGroup(code, group);
        names.insert(names.end(), group.componentNames.begin(), group.componentNames.end());
    }
    code.Line();
    WriteEnum(code, "Component", UniquePascalNames(names, "actions", EnumeratorCount));
    WriteNameArray(code, "ComponentNames", "Size", names);
    code.Close(";");
}

/** @brief C++ type and conversion from a curriculum value (a double) for one parameter. */
std::string FieldType(ScenarioParameter const& parameter)
{
    switch (parameter.type)
    {
    case ParameterType::Int:
        return "int";
    case ParameterType::Bool:
        return "bool";
    case ParameterType::Enum:
        return ToPascalCase(parameter.name);
    case ParameterType::Float:
        break;
    }
    return "double";
}

std::string FieldConversion(ScenarioParameter const& parameter, std::string const& value)
{
    switch (parameter.type)
    {
    case ParameterType::Int:
        return "static_cast<int>(" + value + ")";
    case ParameterType::Bool:
        return value + " != 0.0";
    case ParameterType::Enum:
        return "static_cast<" + ToPascalCase(parameter.name) + ">(static_cast<std::size_t>(" + value + "))";
    case ParameterType::Float:
        break;
    }
    return value;
}

/** @brief Typed scenario struct, filled from one value per parameter of task.json "scenario". */
void WriteScenario(CodeWriter& code, TaskSchema const& schema)
{
    std::vector<std::string> names;
    std::set<std::string> const reserved{"Count", "Names", "From", "Scenario"};
    for (auto const& parameter : schema.scenario)
    {
        names.push_back(parameter.name);
        if (parameter.type == ParameterType::Enum && reserved.count(ToPascalCase(parameter.name)) != 0)
        {
            throw SchemaError("scenario." + parameter.name + ": the name is reserved, rename the parameter");
        }
        if (IsCppKeyword(ToCamelCase(parameter.name)))
        {
            throw SchemaError("scenario." + parameter.name + ": '" + ToCamelCase(parameter.name)
                + "' is a C++ keyword, rename the parameter");
        }
    }
    UniquePascalNames(names, "scenario");
    code.Line("/** @brief Scenario of one episode (task.json \"scenario\"), typed. */");
    code.Open("struct Scenario final");
    code.Line("static constexpr std::size_t Count = " + std::to_string(names.size()) + ";");
    WriteNameArray(code, "Names", "Count", names);
    for (auto const& parameter : schema.scenario)
    {
        if (parameter.type == ParameterType::Enum)
        {
            WriteEnumWithoutCount(code, ToPascalCase(parameter.name), UniquePascalNames(parameter.values,
                "scenario." + parameter.name));
        }
    }
    code.Line();
    for (auto const& parameter : schema.scenario)
    {
        code.Line(FieldType(parameter) + " " + ToCamelCase(parameter.name) + "{};");
    }
    code.Line();
    code.Line("/** @brief Converts curriculum values, in task.json order, into typed fields. */");
    code.Line("template<typename Values>");
    code.Open("static Scenario From(Values const& values)");
    code.Line("Scenario scenario;");
    for (std::size_t index = 0; index < schema.scenario.size(); ++index)
    {
        auto const& parameter = schema.scenario[index];
        code.Line("scenario." + ToCamelCase(parameter.name) + " = "
            + FieldConversion(parameter, "values[" + std::to_string(index) + "]") + ";");
    }
    code.Line("return scenario;");
    code.Close();
    code.Close(";");
}

void WriteRewards(CodeWriter& code, TaskSchema const& schema)
{
    std::vector<std::string> names;
    std::vector<std::string> labels;
    std::string weights;
    for (auto const& channel : schema.rewards)
    {
        names.push_back(channel.name);
        labels.push_back(channel.label);
        weights += (weights.empty() ? "" : ", ") + DoubleLiteral(channel.weight);
    }
    code.Line("/** @brief Reward channels; the reward is the weighted sum of the channels. */");
    code.Open("struct Reward final");
    WriteEnum(code, "Channel", UniquePascalNames(names, "rewards", EnumeratorCount));
    code.Line("static constexpr std::size_t Count = " + std::to_string(names.size()) + ";");
    WriteNameArray(code, "Names", "Count", names);
    WriteNameArray(code, "Labels", "Count", labels);
    code.Line("static constexpr std::array<double, Count> DefaultWeights{" + weights + "};");
    code.Close(";");
}

} // namespace

std::string ToPascalCase(std::string_view identifier)
{
    std::string result;
    bool upperNext = true;
    for (char const character : identifier)
    {
        if (character == '_')
        {
            upperNext = true;
            continue;
        }
        if (upperNext)
        {
            result += static_cast<char>(std::toupper(static_cast<unsigned char>(character)));
            upperNext = false;
        }
        else
        {
            result += character;
        }
    }
    return result;
}

std::string ToCamelCase(std::string_view identifier)
{
    std::string camel = ToPascalCase(identifier);
    if (!camel.empty())
    {
        camel.front() = static_cast<char>(std::tolower(static_cast<unsigned char>(camel.front())));
    }
    return camel;
}

bool IsCppKeyword(std::string const& word)
{
    static std::set<std::string> const keywords{"alignas", "alignof", "and", "and_eq", "asm", "auto", "bitand", "bitor",
        "bool", "break", "case", "catch", "char", "char16_t", "char32_t", "class", "compl", "const", "const_cast",
        "constexpr", "continue", "decltype", "default", "delete", "do", "double", "dynamic_cast", "else", "enum",
        "explicit", "export", "extern", "false", "float", "for", "friend", "goto", "if", "inline", "int", "long",
        "mutable", "namespace", "new", "noexcept", "not", "not_eq", "nullptr", "operator", "or", "or_eq", "private",
        "protected", "public", "register", "reinterpret_cast", "return", "short", "signed", "sizeof", "static",
        "static_assert", "static_cast", "struct", "switch", "template", "this", "thread_local", "throw", "true", "try",
        "typedef", "typeid", "typename", "union", "unsigned", "using", "virtual", "void", "volatile", "wchar_t", "while",
        "xor", "xor_eq"};
    return keywords.count(word) != 0;
}

std::string GenerateTaskLayoutHeader(TaskSchema const& schema, std::string_view sourceName)
{
    detail::RequireCppNamespace(schema.cppNamespace);
    CodeWriter code;
    code.Line("// Generated by ppokit-codegen from " + std::string(sourceName) + ".");
    code.Line("// Do not edit: change the task file instead.");
    code.Line("#pragma once");
    code.Line();
    code.Line("#include <array>");
    code.Line("#include <cstddef>");
    code.Line("#include <cstdint>");
    code.Line();
    code.Line("namespace " + schema.cppNamespace + " {");
    code.Line();
    code.Line("/** @brief Layout of the \"" + schema.name + "\" task. */");
    code.Open("struct TaskLayout final");
    code.Line("static constexpr char const* Name = " + Quoted(schema.name) + ";");
    code.Line("/** @brief Hash of every shape and name a trained network depends on. */");
    code.Line("static constexpr std::uint64_t ShapeHash = " + HexLiteral(schema.shapeHash) + ";");
    code.Line("static constexpr std::uint64_t SemanticHash = " + HexLiteral(SemanticHash(schema)) + ";");
    code.Line("static constexpr std::size_t MinimumAgents = " + std::to_string(schema.minimumAgents) + ";");
    code.Line("static constexpr std::size_t MaximumAgents = " + std::to_string(schema.maximumAgents) + ";");
    code.Line();
    WriteInputLayout(code, "Observation", "Actor observation.", schema.observation, "observation");
    if (schema.critic)
    {
        code.Line();
        WriteInputLayout(code, "Critic", "Critic input.", *schema.critic, "critic");
    }
    code.Line();
    WriteActions(code, schema);
    code.Line();
    WriteRewards(code, schema);
    if (!schema.scenario.empty())
    {
        code.Line();
        WriteScenario(code, schema);
    }
    code.Close(";");
    code.Line();
    code.Line("} // namespace " + schema.cppNamespace);
    return code.Text();
}

void RequireNewProjectNames(TaskSchema const& schema)
{
    (void)GenerateTaskLayoutHeader(schema, "task.json");
    auto const require = [](std::string const& name, std::string const& context) {
        if (IsStandardMacro(ToPascalCase(name))) FailName(name, context);
    };
    for (ObservationGroup const& group : schema.observation.groups)
    {
        require(group.name, "observation");
        for (std::string const& value : group.featureNames) require(value, "observation." + group.name);
    }
    for (ActionGroup const& group : schema.actions)
    {
        require(group.name, "actions");
        for (std::string const& component : group.componentNames) require(component, "actions");
    }
    for (RewardChannel const& channel : schema.rewards) require(channel.name, "rewards");
}

} // namespace ppokit::schema
