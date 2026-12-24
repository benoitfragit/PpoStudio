// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file src/tools/policy_export.cpp
 * @brief Generator of the self-contained C99 header of a trained actor (policy_export.hpp).
 * @details The header is assembled from three parts written while the blocks are walked in
 * graph order: the tables (one constant array per parameter tensor), the locals (one buffer
 * per block output) and the statements of `<prefix>_act`. The C helpers are fixed texts whose
 * arithmetic repeats ppokit/graph/blocks.hpp line for line; only those the actor uses are
 * written, so the header compiles without an unused-function warning.
 */
#include "ppokit/tools/policy_export.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <sstream>

namespace ppokit::tools {

namespace {

using schema::BlockSpec;
using schema::BlockType;

/** @brief Significant digits that read back as the same float, and as the same double. */
constexpr int FloatDigits = 9;
constexpr int DoubleDigits = 17;
/** @brief Literals written on one line of a table. */
constexpr std::size_t LiteralsPerLine = 6;
/** @brief Placeholders of the helper texts: the prefix in lower and in upper case. */
constexpr char LowerMark[] = "@p";
constexpr char UpperMark[] = "@P";
/** @brief The run-time rule of a presence flag and of an action mask: above this, present or allowed. */
constexpr char FlagThreshold[] = "0.5f";

constexpr char SupportedBlocks[] =
    "input (a vector group or a set), dense, mlp, concat, select, layer_norm, add, embedding, gru, lstm, "
    "conv1d, conv2d, pool2d, concat_sets, entity_encoder, masked_attention, masked_pool, set_attention, "
    "gaussian_head, bernoulli_head, categorical_head";

// --- The C helpers. Each repeats the arithmetic of one block, in the same order. ----------------

constexpr char ActivateHelper[] = R"(enum {
    @p_priv_identity, @p_priv_relu, @p_priv_tanh, @p_priv_elu, @p_priv_leaky_relu, @p_priv_gelu,
    @p_priv_sigmoid
};

static float @p_priv_activate(int activation, float x)
{
    switch (activation) {
    case @p_priv_relu: return x > 0.0f ? x : 0.0f;
    case @p_priv_tanh: return tanhf(x);
    case @p_priv_elu: return x > 0.0f ? x : expm1f(x);
    case @p_priv_leaky_relu: return x > 0.0f ? x : @leaky * x;
    case @p_priv_gelu: return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
    case @p_priv_sigmoid: return 1.0f / (1.0f + expf(-x));
    default: break;
    }
    return x;
}

/* y = activation(W x + b), W [outputs x inputs]: the bias first, then the terms in input order. */
static void @p_priv_dense(const float* weights, const float* biases, int inputs, int outputs,
    int activation, const float* input, float* output)
{
    int out, in;
    for (out = 0; out < outputs; ++out) {
        const float* row = weights + (size_t)out * (size_t)inputs;
        float sum = biases[out];
        for (in = 0; in < inputs; ++in) {
            sum += row[in] * input[in];
        }
        output[out] = @p_priv_activate(activation, sum);
    }
}

)";

constexpr char LayerNormHelper[] = R"(/* y = gain * (x - mean) / sqrt(variance + epsilon) + bias over the values of one vector. */
static void @p_priv_layer_norm(const float* gain, const float* bias, float epsilon, int width,
    const float* input, float* output)
{
    const float count = (float)width;
    float sum = 0.0f, squares = 0.0f, mean, deviation;
    int index;
    for (index = 0; index < width; ++index) {
        sum += input[index];
    }
    mean = sum / count;
    for (index = 0; index < width; ++index) {
        const float centred = input[index] - mean;
        output[index] = centred;
        squares += centred * centred;
    }
    deviation = sqrtf(squares / count + epsilon);
    for (index = 0; index < width; ++index) {
        const float normalized = output[index] / deviation;
        output[index] = gain[index] * normalized + bias[index];
    }
}

)";

constexpr char EmbeddingHelper[] = R"(/* The learned vector of each category number; a number out of range is clamped into it. */
static void @p_priv_embedding(const float* table, int features, int categories, int width,
    const float* input, float* output)
{
    int feature;
    for (feature = 0; feature < features; ++feature) {
        const float value = input[feature];
        int category = 0;
        if (value >= 0.0f) {
            category = value < (float)categories ? (int)value : categories - 1;
        }
        memcpy(output + (size_t)feature * (size_t)width,
            table + ((size_t)feature * (size_t)categories + (size_t)category) * (size_t)width,
            (size_t)width * sizeof(float));
    }
}

)";

constexpr char RecurrentHelper[] = R"(static float @p_priv_gate(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* b + W x for one output of a tensor of `width` inputs: the bias first, then the terms in order. */
static float @p_priv_affine(const float* weights, const float* biases, int out, const float* values,
    int width)
{
    const float* row = weights + (size_t)out * (size_t)width;
    float sum = biases[out];
    int in;
    for (in = 0; in < width; ++in) {
        sum += row[in] * values[in];
    }
    return sum;
}

)";

constexpr char GruHelper[] = R"(/* GRU (PyTorch convention): `memory` holds h, replaced by the next state, which is the output. */
static void @p_priv_gru(const float* wx, const float* wh, const float* bx, const float* bh, int inputs,
    int width, const float* input, float* memory, float* output)
{
    int unit;
    for (unit = 0; unit < width; ++unit) {
        const float reset = @p_priv_gate(@p_priv_affine(wx, bx, unit, input, inputs)
            + @p_priv_affine(wh, bh, unit, memory, width));
        const float update = @p_priv_gate(@p_priv_affine(wx, bx, width + unit, input, inputs)
            + @p_priv_affine(wh, bh, width + unit, memory, width));
        const float state_candidate = @p_priv_affine(wh, bh, 2 * width + unit, memory, width);
        const float candidate =
            tanhf(@p_priv_affine(wx, bx, 2 * width + unit, input, inputs) + reset * state_candidate);
        output[unit] = (1.0f - update) * candidate + update * memory[unit];
    }
    memcpy(memory, output, (size_t)width * sizeof(float));
}

)";

constexpr char LstmHelper[] = R"(/* LSTM (PyTorch convention): `memory` holds h then the cell c, replaced by the next ones; the output is h. */
static void @p_priv_lstm(const float* wx, const float* wh, const float* bx, const float* bh, int inputs,
    int width, const float* input, float* memory, float* output)
{
    float* cells = memory + width;
    int unit;
    for (unit = 0; unit < width; ++unit) {
        const float in = @p_priv_gate(@p_priv_affine(wx, bx, unit, input, inputs)
            + @p_priv_affine(wh, bh, unit, memory, width));
        const float forget = @p_priv_gate(@p_priv_affine(wx, bx, width + unit, input, inputs)
            + @p_priv_affine(wh, bh, width + unit, memory, width));
        const float candidate = tanhf(@p_priv_affine(wx, bx, 2 * width + unit, input, inputs)
            + @p_priv_affine(wh, bh, 2 * width + unit, memory, width));
        const float out = @p_priv_gate(@p_priv_affine(wx, bx, 3 * width + unit, input, inputs)
            + @p_priv_affine(wh, bh, 3 * width + unit, memory, width));
        const float cell = forget * cells[unit] + in * candidate;
        cells[unit] = cell;
        output[unit] = out * tanhf(cell);
    }
    memcpy(memory, output, (size_t)width * sizeof(float));
}

)";

constexpr char PresenceHelper[] = R"(/* The presence of each entity of a set: its mask feature above the flag threshold. */
static void @p_priv_presence(const float* set, int capacity, int width, int feature, unsigned char* mask)
{
    int entity;
    for (entity = 0; entity < capacity; ++entity) {
        mask[entity] = set[(size_t)entity * (size_t)width + (size_t)feature] > @flag ? 1 : 0;
    }
}

)";

constexpr char EntityEncoderHelper[] = R"(/* The dense layer of every present entity (every entity with `encode_absent`); the others are zeros. */
static void @p_priv_entity_encoder(const float* weights, const float* biases, int capacity, int features,
    int width, int activation, int encode_absent, const float* set, const unsigned char* mask, float* output)
{
    int entity;
    memset(output, 0, (size_t)capacity * (size_t)width * sizeof(float));
    for (entity = 0; entity < capacity; ++entity) {
        if (encode_absent || mask[entity]) {
            @p_priv_dense(weights, biases, features, width, activation, set + (size_t)entity * (size_t)features,
                output + (size_t)entity * (size_t)width);
        }
    }
}

)";

constexpr char DotHelper[] = R"(/* The terms of a dot product added in order. */
static float @p_priv_dot(const float* left, const float* right, int width)
{
    float sum = 0.0f;
    int index;
    for (index = 0; index < width; ++index) {
        sum += left[index] * right[index];
    }
    return sum;
}

/* The softmax of `scores` over the entities `mask` keeps (all without mask), shifted by the largest. */
static void @p_priv_softmax(float* scores, const unsigned char* mask, int capacity, float largest)
{
    float denominator = 0.0f;
    int entity;
    for (entity = 0; entity < capacity; ++entity) {
        if (mask == 0 || mask[entity]) {
            scores[entity] = expf(scores[entity] - largest);
            denominator += scores[entity];
        }
    }
    for (entity = 0; entity < capacity; ++entity) {
        if (mask == 0 || mask[entity]) {
            scores[entity] /= denominator;
        }
    }
}

)";

constexpr char MaskedAttentionHelper[] = R"(/* One query over a set: softmax(q . k / sqrt(width)) over the present entities, zeros for none;
   with `filled`, every entity, an absent one with `fill` added to its score. `weights`: capacity values. */
static void @p_priv_masked_attention(int capacity, int width, int filled, float fill, const float* query,
    const float* keys, const float* set, const unsigned char* mask, float* weights, float* output)
{
    const float root = sqrtf((float)width);
    const float scale = 1.0f / root;
    float largest = -INFINITY;
    int entity, d, present = 0;
    for (entity = 0; entity < capacity; ++entity) {
        float score;
        weights[entity] = 0.0f;
        if (filled) {
            score = @p_priv_dot(query, keys + (size_t)entity * (size_t)width, width) / root;
            if (!mask[entity]) {
                score += fill;
            }
        } else if (mask[entity]) {
            score = @p_priv_dot(query, keys + (size_t)entity * (size_t)width, width) * scale;
            ++present;
        } else {
            continue;
        }
        weights[entity] = score;
        largest = largest < score ? score : largest;
    }
    memset(output, 0, (size_t)width * sizeof(float));
    if (!filled && present == 0) {
        return;
    }
    @p_priv_softmax(weights, filled ? 0 : mask, capacity, largest);
    for (entity = 0; entity < capacity; ++entity) {
        if (filled || mask[entity]) {
            for (d = 0; d < width; ++d) {
                output[d] += weights[entity] * set[(size_t)entity * (size_t)width + (size_t)d];
            }
        }
    }
}

)";

constexpr char MaskedPoolHelper[] = R"(/* Mean or maximum (`maximum`) of each feature over the present entities; `fill` (0 unless a maximum
   has a fill value) for a set without any, and the start of a maximum with a fill value. */
static void @p_priv_masked_pool(int capacity, int width, int maximum, int filled, float fill, const float* set,
    const unsigned char* mask, float* output)
{
    int entity, d, present = 0;
    for (entity = 0; entity < capacity; ++entity) {
        present += mask[entity] ? 1 : 0;
    }
    for (d = 0; d < width; ++d) {
        output[d] = fill;
    }
    if (present == 0) {
        return;
    }
    for (d = 0; d < width; ++d) {
        float value = maximum ? (filled ? fill : -INFINITY) : 0.0f;
        for (entity = 0; entity < capacity; ++entity) {
            if (mask[entity]) {
                const float x = set[(size_t)entity * (size_t)width + (size_t)d];
                if (maximum) {
                    value = value < x ? x : value;
                } else {
                    value += x;
                }
            }
        }
        output[d] = maximum ? value : value / (float)present;
    }
}

)";

constexpr char SetAttentionHelper[] = R"(/* W x for one entity: each output adds its terms in input order. */
static void @p_priv_project(const float* weights, const float* entity, int width, float* output)
{
    int unit;
    for (unit = 0; unit < width; ++unit) {
        output[unit] = @p_priv_dot(weights + (size_t)unit * (size_t)width, entity, width);
    }
}

/* Self-attention between the present entities of a set (absent ones: zeros); `residual` adds each entity.
   `scratch`: queries, keys and values of the set, then one row of weights (3 x capacity x width + capacity). */
static void @p_priv_set_attention(const float* wq, const float* wk, const float* wv, int capacity, int width,
    int residual, const float* set, const unsigned char* mask, float* scratch, float* output)
{
    const size_t size = (size_t)capacity * (size_t)width;
    const float scale = 1.0f / sqrtf((float)width);
    float* queries = scratch;
    float* keys = scratch + size;
    float* values = scratch + 2 * size;
    float* weights = scratch + 3 * size;
    int reader, read, d;
    for (read = 0; read < capacity; ++read) {
        if (mask[read]) {
            const float* entity = set + (size_t)read * (size_t)width;
            @p_priv_project(wq, entity, width, queries + (size_t)read * (size_t)width);
            @p_priv_project(wk, entity, width, keys + (size_t)read * (size_t)width);
            @p_priv_project(wv, entity, width, values + (size_t)read * (size_t)width);
        }
    }
    memset(output, 0, size * sizeof(float));
    for (reader = 0; reader < capacity; ++reader) {
        float* out = output + (size_t)reader * (size_t)width;
        float largest = -INFINITY;
        if (!mask[reader]) {
            continue;
        }
        for (read = 0; read < capacity; ++read) {
            if (mask[read]) {
                weights[read] = @p_priv_dot(queries + (size_t)reader * (size_t)width,
                    keys + (size_t)read * (size_t)width, width) * scale;
                largest = largest < weights[read] ? weights[read] : largest;
            }
        }
        @p_priv_softmax(weights, mask, capacity, largest);
        for (read = 0; read < capacity; ++read) {
            if (mask[read]) {
                for (d = 0; d < width; ++d) {
                    out[d] += weights[read] * values[(size_t)read * (size_t)width + (size_t)d];
                }
            }
        }
        if (residual) {
            for (d = 0; d < width; ++d) {
                out[d] = set[(size_t)reader * (size_t)width + (size_t)d] + out[d];
            }
        }
    }
}

)";

constexpr char ConvolutionHelper[] = R"(/* The channels of a convolution between their padding: `top` rows of zeros above (and below, up to
   `padded_height`), each row between `left` and `right` values: zeros, or the other end of the row. */
static void @p_priv_pad(const float* input, int channels, int height, int width, int top, int padded_height,
    int left, int right, int circular, float* padded)
{
    const int padded_width = left + width + right;
    int channel, line;
    memset(padded, 0, (size_t)channels * (size_t)padded_height * (size_t)padded_width * sizeof(float));
    for (channel = 0; channel < channels; ++channel) {
        for (line = 0; line < height; ++line) {
            const float* row = input + ((size_t)channel * (size_t)height + (size_t)line) * (size_t)width;
            float* target = padded + ((size_t)channel * (size_t)padded_height + (size_t)(top + line)) * (size_t)padded_width;
            memcpy(target + left, row, (size_t)width * sizeof(float));
            if (circular) {
                memcpy(target, row + width - left, (size_t)left * sizeof(float));
                memcpy(target + left + width, row, (size_t)right * sizeof(float));
            }
        }
    }
}

/* y[f][i][j] = activation(b[f] + the terms W[f][c][u][v] x[c][i * stride + u][j * stride + v]), added
   channel after channel, kernel row after kernel row, kernel column after kernel column (a conv1d: one row). */
static void @p_priv_convolve(const float* weights, const float* biases, int channels, int padded_height,
    int padded_width, int filters, int kernel_height, int kernel_width, int stride, int output_height,
    int output_width, int activation, const float* padded, float* output)
{
    int filter, line, column, channel, u, v;
    for (filter = 0; filter < filters; ++filter) {
        for (line = 0; line < output_height; ++line) {
            for (column = 0; column < output_width; ++column) {
                float sum = biases[filter];
                for (channel = 0; channel < channels; ++channel) {
                    const float* grid = padded + (size_t)channel * (size_t)padded_height * (size_t)padded_width;
                    const float* kernel = weights
                        + ((size_t)filter * (size_t)channels + (size_t)channel) * (size_t)kernel_height * (size_t)kernel_width;
                    for (u = 0; u < kernel_height; ++u) {
                        for (v = 0; v < kernel_width; ++v) {
                            sum += kernel[u * kernel_width + v]
                                * grid[(size_t)(line * stride + u) * (size_t)padded_width + (size_t)(column * stride + v)];
                        }
                    }
                }
                output[((size_t)filter * (size_t)output_height + (size_t)line) * (size_t)output_width + (size_t)column] =
                    @p_priv_activate(activation, sum);
            }
        }
    }
}

)";

constexpr char Pool2dHelper[] = R"(/* The maximum (the first value that reaches it) or the mean of each `kernel` x `kernel` window of every grid. */
static void @p_priv_pool2d(int channels, int height, int width, int kernel, int stride, int output_height,
    int output_width, int maximum, const float* input, float* output)
{
    const float area = (float)(kernel * kernel);
    int channel, line, column, u, v;
    for (channel = 0; channel < channels; ++channel) {
        const float* grid = input + (size_t)channel * (size_t)height * (size_t)width;
        for (line = 0; line < output_height; ++line) {
            for (column = 0; column < output_width; ++column) {
                const size_t corner = (size_t)(line * stride) * (size_t)width + (size_t)(column * stride);
                size_t best = corner;
                float sum = 0.0f;
                for (u = 0; u < kernel; ++u) {
                    for (v = 0; v < kernel; ++v) {
                        const size_t candidate = corner + (size_t)u * (size_t)width + (size_t)v;
                        if (maximum) {
                            best = grid[candidate] > grid[best] ? candidate : best;
                        } else {
                            sum += grid[candidate];
                        }
                    }
                }
                *output++ = maximum ? grid[best] : sum / area;
            }
        }
    }
}

)";

constexpr char ModeHelper[] = R"(/* The allowed category of largest logit, the first one on a tie; 0 when the mask allows none. */
static float @p_priv_mode(const float* logits, const float* mask, int categories)
{
    int best = categories, category;
    for (category = 0; category < categories; ++category) {
        if ((mask == 0 || mask[category] > @flag) && (best == categories || logits[category] > logits[best])) {
            best = category;
        }
    }
    return best == categories ? 0.0f : (float)best;
}

)";

/** @brief Switches the fusion of a multiply and an add off for the implementation, as in the PPOStudio build. */
constexpr char ContractionOff[] = R"(/* Floating point as written: no fused multiply-add, as in the library the policy was trained with. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(_MSC_VER)
#pragma fp_contract (off)
#endif

)";

constexpr char ContractionRestore[] = R"(
#if defined(__clang__)
#pragma STDC FP_CONTRACT DEFAULT
#elif defined(__GNUC__)
#pragma GCC pop_options
#elif defined(_MSC_VER)
#pragma fp_contract (on)
#endif
)";

// --- Literals and names ----------------------------------------------------------------------

/** @brief `text` with a decimal point when it reads as an integer, so that it is a floating literal. */
std::string AsFloating(std::string text)
{
    if (text.find_first_of(".eE") == std::string::npos)
    {
        text += ".0";
    }
    return text;
}

/**
 * @brief A C literal that reads back as `value`, bit for bit.
 * @param what What the value is, for the message of a non-finite one.
 * @throws PolicyExportError for an infinite value or a NaN: C has no literal for them.
 */
std::string FloatLiteral(float value, std::string const& what)
{
    if (!std::isfinite(value))
    {
        throw PolicyExportError("export: " + what + " holds a value that is not a finite number: the policy "
                                "cannot be written as C constants (the training diverged?)");
    }
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", FloatDigits, static_cast<double>(value));
    float const read = std::strtof(text, nullptr);
    if (std::memcmp(&read, &value, sizeof(float)) != 0)
    {
        throw PolicyExportError("export: " + what + ": the literal " + text + " does not read back as the same float");
    }
    return AsFloating(text) + "f";
}

/** @brief A C literal that reads back as the finite double `value`. */
std::string DoubleLiteral(double value, std::string const& what)
{
    if (!std::isfinite(value))
    {
        throw PolicyExportError("export: " + what + " is not a finite number");
    }
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", DoubleDigits, value);
    return AsFloating(text);
}

std::string Replaced(std::string text, std::string const& mark, std::string const& by)
{
    for (std::size_t at = text.find(mark); at != std::string::npos; at = text.find(mark, at + by.size()))
    {
        text.replace(at, mark.size(), by);
    }
    return text;
}

char UpperOf(char letter) noexcept
{
    return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
}

std::string UpperCase(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), UpperOf);
    return text;
}

/** @brief `text` safe inside a C comment: a name of task.json cannot close it. */
std::string InComment(std::string text)
{
    text = Replaced(std::move(text), "*/", "* /");
    std::replace(text.begin(), text.end(), '\n', ' ');
    std::replace(text.begin(), text.end(), '\r', ' ');
    return text;
}

bool IsSetBlock(BlockSpec const& block) noexcept
{
    return block.output.kind == graph::SignalKind::Set;
}

/**
 * @brief Whether the C export writes the block: everything an actor computes with a fixed
 *        size and a fixed order of operations. Not a value head (critic only) nor a component
 *        DLL, whose arithmetic is not PPOKit's.
 */
bool IsExported(BlockSpec const& block) noexcept
{
    return block.type != BlockType::Value && block.type != BlockType::Component;
}

/** @brief `'name' (type)`, with the kind of signal of an input block. */
std::string DescribeBlock(BlockSpec const& block)
{
    std::string type = schema::BlockTypeName(block.type);
    if (block.type == BlockType::Input && IsSetBlock(block))
    {
        type += " of a set";
    }
    if (block.type == BlockType::Component)
    {
        type = "component DLL";
    }
    return "'" + block.name + "' (" + type + ")";
}

/** @brief Name of an activation in the generated enumeration, after the prefix: `relu` of `<prefix>_priv_relu`. */
char const* ActivationName(graph::Activation activation) noexcept
{
    switch (activation)
    {
    case graph::Activation::Relu:
        return "relu";
    case graph::Activation::Tanh:
        return "tanh";
    case graph::Activation::Elu:
        return "elu";
    case graph::Activation::LeakyRelu:
        return "leaky_relu";
    case graph::Activation::Gelu:
        return "gelu";
    case graph::Activation::Sigmoid:
        return "sigmoid";
    case graph::Activation::Identity:
        break;
    }
    return "identity";
}

/** @brief The action components that follow an activity rule: the last rule of an axis decides, as at run time. */
std::map<std::size_t, heads::ComponentActivity> ActivityOfAxis(heads::ActionHeads const& heads)
{
    std::map<std::size_t, heads::ComponentActivity> activities;
    for (heads::ComponentActivity const& activity : heads.activities)
    {
        activities[activity.axis] = activity;
    }
    return activities;
}

/** @brief Writes the header of one model; see the file comment. */
class HeaderWriter final
{
public:
    explicit HeaderWriter(PolicyExportModel const& model)
        : model_(model), lower_(model.prefix), upper_(UpperCase(model.prefix)),
          activities_(ActivityOfAxis(model.heads))
    {
    }

    std::string Write()
    {
        for (std::size_t index = 0; index < model_.actor->blocks.size(); ++index)
        {
            EmitBlock(index);
        }
        EmitAction();
        std::ostringstream header;
        WriteIntroduction(header);
        WriteDeclarations(header);
        WriteImplementation(header);
        return header.str();
    }

private:
    /**
     * @brief Where the output of an emitted block is read: a C expression of type `const float*`
     *        and, for a set, the name of its presence mask (`unsigned char[capacity]`).
     */
    struct Output final
    {
        std::string expression;
        /** @brief Values of a vector; values of each entity of a set. */
        std::size_t width = 0;
        std::size_t capacity = 1;
        std::string mask;
    };

    std::string Name(std::string const& suffix) const { return lower_ + "_priv_" + suffix; }
    std::string Expand(std::string text) const
    {
        text = Replaced(std::move(text), LowerMark, lower_);
        return Replaced(std::move(text), UpperMark, upper_);
    }

    Output const& Source(BlockSpec const& block, std::size_t port) const { return outputs_.at(block.sources.at(port)); }

    /** @brief The parameter tensors of the graph node of `block`, in its stable order. */
    std::vector<graph::Parameter*> ParametersOf(BlockSpec const& block) const
    {
        std::vector<graph::Parameter*> parameters;
        model_.graph->At(model_.graph->Find(block.name)).CollectParameters(parameters);
        return parameters;
    }

    /** @brief Writes one tensor as a constant array; returns its name. */
    std::string Table(std::size_t block, std::size_t tensor, graph::Parameter const& parameter, std::size_t expected)
    {
        std::string const blockName = model_.actor->blocks[block].name;
        if (parameter.value.size() != expected)
        {
            throw PolicyExportError("export: block '" + blockName + "': a tensor of " + std::to_string(expected)
                + " values was expected, the graph holds " + std::to_string(parameter.value.size()));
        }
        std::string const name = Name("w" + std::to_string(block) + "_" + std::to_string(tensor));
        tables_ << "static const float " << name << "[" << parameter.value.size() << "] = {";
        for (std::size_t index = 0; index < parameter.value.size(); ++index)
        {
            tables_ << (index % LiteralsPerLine == 0 ? "\n    " : " ")
                    << FloatLiteral(parameter.value[index], "block '" + blockName + "'")
                    << (index + 1 == parameter.value.size() ? "" : ",");
        }
        tables_ << "\n};\n";
        return name;
    }

    /** @brief Declares the local buffer of a block output; returns its name. */
    std::string Buffer(std::string const& name, std::size_t width)
    {
        locals_ << "    float " << name << "[" << width << "];\n";
        return name;
    }

    /** @brief Declares the presence mask of a set of `capacity` entities; returns its name. */
    std::string MaskBuffer(std::string const& name, std::size_t capacity)
    {
        locals_ << "    unsigned char " << name << "[" << capacity << "];\n";
        return name;
    }

    void Comment(BlockSpec const& block)
    {
        body_ << "    /* " << InComment(DescribeBlock(block)) << " */\n";
    }

    void EmitBlock(std::size_t index)
    {
        BlockSpec const& block = model_.actor->blocks[index];
        if (block.type == BlockType::Input)
        {
            outputs_[block.name] = InputOf(index, block);
            return;
        }
        Comment(block);
        std::string const buffer = "b" + std::to_string(index);
        if (IsSetBlock(block))
        {
            outputs_[block.name] = EmitSetBlock(index, block, buffer);
            return;
        }
        switch (block.type)
        {
        case BlockType::Dense:
        case BlockType::GaussianHead:
        case BlockType::BernoulliHead:
        case BlockType::CategoricalHead:
            EmitDense(index, block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Mlp:
            EmitMlp(index, block, buffer);
            return;
        case BlockType::Concat:
            EmitConcat(block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Select:
            EmitSelect(block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Add:
            EmitAdd(block, Buffer(buffer, block.output.width));
            break;
        case BlockType::LayerNorm:
            EmitLayerNorm(index, block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Embedding:
            EmitEmbedding(index, block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Gru:
        case BlockType::Lstm:
            EmitRecurrent(index, block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Conv1d:
        case BlockType::Conv2d:
            EmitConvolution(index, block, Buffer(buffer, block.output.width));
            break;
        case BlockType::Pool2d:
            EmitPool2d(block, Buffer(buffer, block.output.width));
            break;
        case BlockType::MaskedAttention:
            EmitMaskedAttention(block, buffer, Buffer(buffer, block.output.width));
            break;
        case BlockType::MaskedPool:
            EmitMaskedPool(block, Buffer(buffer, block.output.width));
            break;
        default:
            throw PolicyExportError("export: block " + DescribeBlock(block) + " is not supported");
        }
        outputs_[block.name] = {buffer, block.output.width};
    }

    /**
     * @brief The slice of the (normalized) observation an input block reads; for a set, with
     *        the presence of its entities read from their mask feature (graph::InputBinder).
     */
    Output InputOf(std::size_t index, BlockSpec const& block)
    {
        auto const place = std::find(model_.actor->inputs.begin(), model_.actor->inputs.end(), block.name);
        std::size_t const input = static_cast<std::size_t>(place - model_.actor->inputs.begin());
        if (input >= model_.inputs.size())
        {
            throw PolicyExportError("export: input block '" + block.name + "' has no observation slice");
        }
        graph::InputSlice const& slice = model_.inputs[input];
        Output output{"(input + " + std::to_string(slice.offset) + ")", block.output.width, 1, {}};
        if (!IsSetBlock(block))
        {
            return output;
        }
        if (!slice.maskFeature)
        {
            throw PolicyExportError("export: input block '" + block.name + "' is a set without a mask feature");
        }
        usesPresence_ = true;
        Comment(block);
        output.capacity = block.output.capacity;
        output.mask = MaskBuffer("b" + std::to_string(index) + "_mask", output.capacity);
        body_ << "    " << Name("presence") << "(" << output.expression << ", " << output.capacity << ", "
              << output.width << ", " << *slice.maskFeature << ", " << output.mask << ");\n";
        return output;
    }

    /** @brief A block whose output is a set: its values and its presence mask. */
    Output EmitSetBlock(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        Output output{Buffer(buffer, block.output.Size()), block.output.width, block.output.capacity, {}};
        switch (block.type)
        {
        case BlockType::ConcatSets:
            output.mask = EmitConcatSets(block, buffer, output.expression);
            break;
        case BlockType::EntityEncoder:
            output.mask = EmitEntityEncoder(index, block, output.expression);
            break;
        case BlockType::SetAttention:
            output.mask = EmitSetAttention(index, block, buffer, output.expression);
            break;
        default:
            throw PolicyExportError("export: block " + DescribeBlock(block) + " is not supported");
        }
        return output;
    }

    /** @brief The sets one after the other, and their masks: graph::ConcatSetsNode. */
    std::string EmitConcatSets(BlockSpec const& block, std::string const& buffer, std::string const& values)
    {
        std::string const mask = MaskBuffer(buffer + "_mask", block.output.capacity);
        std::size_t entities = 0;
        for (std::size_t port = 0; port < block.sources.size(); ++port)
        {
            Output const& source = Source(block, port);
            Copy(values + " + " + std::to_string(entities * block.output.width), source.expression,
                source.capacity * source.width);
            body_ << "    memcpy(" << mask << " + " << entities << ", " << source.mask << ", " << source.capacity
                  << ");\n";
            entities += source.capacity;
        }
        return mask;
    }

    /** @brief The dense layer of every present entity (graph::EntityEncoder); the mask is the input's. */
    std::string EmitEntityEncoder(std::size_t index, BlockSpec const& block, std::string const& values)
    {
        usesDense_ = true;
        usesEntityEncoder_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        Output const& source = Source(block, 0);
        std::string const weights = Table(index, 0, *parameters.at(0), block.output.width * source.width);
        std::string const biases = Table(index, 1, *parameters.at(1), block.output.width);
        body_ << "    " << Name("entity_encoder") << "(" << weights << ", " << biases << ", " << source.capacity << ", "
              << source.width << ", " << block.output.width << ", " << Name(ActivationName(block.activation)) << ", "
              << (block.encodeAbsent ? 1 : 0) << ", " << source.expression << ", " << source.mask << ", " << values
              << ");\n";
        return source.mask;
    }

    /** @brief Self-attention between the present entities (graph::SetAttention); the mask is the input's. */
    std::string EmitSetAttention(std::size_t index, BlockSpec const& block, std::string const& buffer,
        std::string const& values)
    {
        usesAttention_ = true;
        usesSetAttention_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        Output const& source = Source(block, 0);
        std::size_t const square = source.width * source.width;
        std::string const queries = Table(index, 0, *parameters.at(0), square);
        std::string const keys = Table(index, 1, *parameters.at(1), square);
        std::string const projections = Table(index, 2, *parameters.at(2), square);
        std::size_t const scratchSize = 3 * source.capacity * source.width + source.capacity;
        std::string const scratch = Buffer(buffer + "_scratch", scratchSize);
        body_ << "    " << Name("set_attention") << "(" << queries << ", " << keys << ", " << projections << ", "
              << source.capacity << ", " << source.width << ", " << (block.residual ? 1 : 0) << ", "
              << source.expression << ", " << source.mask << ", " << scratch << ", " << values << ");\n";
        return source.mask;
    }

    /** @brief One query over a set (graph::MaskedAttention): masked, or with a fill value. */
    void EmitMaskedAttention(BlockSpec const& block, std::string const& name, std::string const& buffer)
    {
        usesAttention_ = true;
        usesMaskedAttention_ = true;
        Output const& query = Source(block, 0);
        Output const& set = Source(block, 1);
        Output const& keys = block.keys ? Source(block, 2) : set;
        std::string const weights = Buffer(name + "_weights", set.capacity);
        body_ << "    " << Name("masked_attention") << "(" << set.capacity << ", " << set.width << ", "
              << (block.maskFill ? 1 : 0) << ", " << FillLiteral(block) << ", " << query.expression << ", "
              << keys.expression << ", " << set.expression << ", " << set.mask << ", " << weights << ", " << buffer
              << ");\n";
    }

    /** @brief Mean or maximum over the present entities (graph::MaskedPool). */
    void EmitMaskedPool(BlockSpec const& block, std::string const& buffer)
    {
        usesMaskedPool_ = true;
        Output const& set = Source(block, 0);
        body_ << "    " << Name("masked_pool") << "(" << set.capacity << ", " << set.width << ", "
              << (block.pool == graph::PoolMode::Max ? 1 : 0) << ", " << (block.maskFill ? 1 : 0) << ", "
              << FillLiteral(block) << ", " << set.expression << ", " << set.mask << ", " << buffer << ");\n";
    }

    /** @brief The fill value of a block ("mask_fill"), 0 without one. */
    std::string FillLiteral(BlockSpec const& block) const
    {
        return FloatLiteral(block.maskFill.value_or(0.F), "mask_fill of block '" + block.name + "'");
    }

    /**
     * @brief A conv1d (one row of `channels` lines) or a conv2d (`channels` grids): the input
     *        between its padding into a scratch buffer, then graph::Conv1d / graph::Conv2d.
     */
    void EmitConvolution(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesDense_ = true;
        usesConvolution_ = true;
        schema::ConvolutionSpec const& convolution = block.convolution;
        Output const& source = Source(block, 0);
        bool const grid = block.type == BlockType::Conv2d;
        std::size_t const channels = convolution.channels;
        std::size_t const height = grid ? convolution.height : 1;
        std::size_t const width = source.width / (channels * height);
        graph::ConvPadding const vertical = grid ? graph::VerticalPadding(convolution.gridPadding) : graph::ConvPadding::None;
        graph::ConvPadding const horizontal =
            grid ? graph::HorizontalPadding(convolution.gridPadding) : convolution.padding;
        std::size_t const kernelHeight = grid ? convolution.kernel : 1;
        std::size_t const top = graph::ConvPaddingBefore(kernelHeight, vertical);
        std::size_t const paddedHeight = height + top + graph::ConvPaddingAfter(kernelHeight, vertical);
        std::size_t const left = graph::ConvPaddingBefore(convolution.kernel, horizontal);
        std::size_t const right = graph::ConvPaddingAfter(convolution.kernel, horizontal);
        std::size_t const outputHeight = graph::ConvOutputLength(height, kernelHeight, convolution.stride, vertical);
        std::size_t const outputWidth =
            graph::ConvOutputLength(width, convolution.kernel, convolution.stride, horizontal);
        if (convolution.filters * outputHeight * outputWidth != block.output.width)
        {
            throw PolicyExportError("export: block " + DescribeBlock(block) + ": its output is not filters x positions");
        }
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        std::string const weights =
            Table(index, 0, *parameters.at(0), convolution.filters * channels * kernelHeight * convolution.kernel);
        std::string const biases = Table(index, 1, *parameters.at(1), convolution.filters);
        std::string const padded = Buffer(buffer + "_padded", channels * paddedHeight * (left + width + right));
        body_ << "    " << Name("pad") << "(" << source.expression << ", " << channels << ", " << height << ", " << width
              << ", " << top << ", " << paddedHeight << ", " << left << ", " << right << ", "
              << (horizontal == graph::ConvPadding::Circular ? 1 : 0) << ", " << padded << ");\n"
              << "    " << Name("convolve") << "(" << weights << ", " << biases << ", " << channels << ", "
              << paddedHeight << ", " << left + width + right << ", " << convolution.filters << ", " << kernelHeight
              << ", " << convolution.kernel << ", " << convolution.stride << ", " << outputHeight << ", "
              << outputWidth << ", " << Name(ActivationName(block.activation)) << ", " << padded << ", " << buffer
              << ");\n";
    }

    /** @brief The windows of every grid (graph::Pool2d). */
    void EmitPool2d(BlockSpec const& block, std::string const& buffer)
    {
        usesPool2d_ = true;
        schema::ConvolutionSpec const& grid = block.convolution;
        std::size_t const outputHeight =
            graph::ConvOutputLength(grid.height, grid.kernel, grid.stride, graph::ConvPadding::None);
        std::size_t const outputWidth =
            graph::ConvOutputLength(grid.width, grid.kernel, grid.stride, graph::ConvPadding::None);
        body_ << "    " << Name("pool2d") << "(" << grid.channels << ", " << grid.height << ", " << grid.width << ", "
              << grid.kernel << ", " << grid.stride << ", " << outputHeight << ", " << outputWidth << ", "
              << (block.pool == graph::PoolMode::Max ? 1 : 0) << ", " << Source(block, 0).expression << ", " << buffer
              << ");\n";
    }

    /** @brief A dense layer or the linear layer of a head (identity): tensors 0 and 1 of the node. */
    void EmitDense(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesDense_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        Output const& source = Source(block, 0);
        graph::Activation const activation =
            block.type == BlockType::Dense ? block.activation : graph::Activation::Identity;
        std::string const weights = Table(index, 0, *parameters.at(0), block.output.width * source.width);
        std::string const biases = Table(index, 1, *parameters.at(1), block.output.width);
        DenseCall(weights, biases, source.width, block.output.width, activation, source.expression, buffer);
    }

    void DenseCall(std::string const& weights, std::string const& biases, std::size_t inputs, std::size_t outputs,
        graph::Activation activation, std::string const& input, std::string const& output)
    {
        body_ << "    " << Name("dense") << "(" << weights << ", " << biases << ", " << inputs << ", " << outputs << ", "
              << Name(ActivationName(activation)) << ", " << input << ", " << output << ");\n";
    }

    /** @brief The layers of an mlp, each into its own buffer; the output is the last one. */
    void EmitMlp(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesDense_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        Output previous = Source(block, 0);
        for (std::size_t layer = 0; layer < block.layers; ++layer)
        {
            std::string const weights =
                Table(index, 2 * layer, *parameters.at(2 * layer), block.width * previous.width);
            std::string const biases = Table(index, 2 * layer + 1, *parameters.at(2 * layer + 1), block.width);
            std::string const output = Buffer(buffer + "_" + std::to_string(layer), block.width);
            DenseCall(weights, biases, previous.width, block.width, block.activation, previous.expression, output);
            previous = {output, block.width};
        }
        outputs_[block.name] = previous;
    }

    void Copy(std::string const& target, std::string const& source, std::size_t count)
    {
        body_ << "    memcpy(" << target << ", " << source << ", " << count << " * sizeof(float));\n";
    }

    void EmitConcat(BlockSpec const& block, std::string const& buffer)
    {
        std::size_t offset = 0;
        for (std::size_t port = 0; port < block.sources.size(); ++port)
        {
            Output const& source = Source(block, port);
            Copy(buffer + " + " + std::to_string(offset), source.expression, source.width);
            offset += source.width;
        }
    }

    void EmitSelect(BlockSpec const& block, std::string const& buffer)
    {
        Output const& source = Source(block, 0);
        for (std::size_t index = 0; index < block.indices.size(); ++index)
        {
            body_ << "    " << buffer << "[" << index << "] = " << source.expression << "[" << block.indices[index]
                  << "];\n";
        }
    }

    /** @brief in1 + in2 + ...: the first vector copied, the others added in port order. */
    void EmitAdd(BlockSpec const& block, std::string const& buffer)
    {
        usesIndex_ = true;
        Copy(buffer, Source(block, 0).expression, block.output.width);
        for (std::size_t port = 1; port < block.sources.size(); ++port)
        {
            body_ << "    for (index = 0; index < " << block.output.width << "; ++index) " << buffer << "[index] += "
                  << Source(block, port).expression << "[index];\n";
        }
    }

    void EmitLayerNorm(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesLayerNorm_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        std::string const gain = Table(index, 0, *parameters.at(0), block.output.width);
        std::string const bias = Table(index, 1, *parameters.at(1), block.output.width);
        body_ << "    " << Name("layer_norm") << "(" << gain << ", " << bias << ", "
              << FloatLiteral(block.epsilon, "epsilon of block '" + block.name + "'") << ", " << block.output.width << ", "
              << Source(block, 0).expression << ", " << buffer << ");\n";
    }

    void EmitEmbedding(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesEmbedding_ = true;
        Output const& source = Source(block, 0);
        std::string const table =
            Table(index, 0, *ParametersOf(block).at(0), source.width * block.categories * block.width);
        body_ << "    " << Name("embedding") << "(" << table << ", " << source.width << ", " << block.categories << ", "
              << block.width << ", " << source.expression << ", " << buffer << ");\n";
    }

    /** @brief A gru or an lstm: its place in the memory follows the recurrent blocks before it. */
    void EmitRecurrent(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        bool const lstm = block.type == BlockType::Lstm;
        std::size_t const gates = lstm ? 4 : 3;
        (lstm ? usesLstm_ : usesGru_) = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        Output const& source = Source(block, 0);
        std::size_t const width = block.width;
        std::string const inputWeights = Table(index, 0, *parameters.at(0), gates * width * source.width);
        std::string const stateWeights = Table(index, 1, *parameters.at(1), gates * width * width);
        std::string const inputBiases = Table(index, 2, *parameters.at(2), gates * width);
        std::string const stateBiases = Table(index, 3, *parameters.at(3), gates * width);
        body_ << "    " << Name(lstm ? "lstm" : "gru") << "(" << inputWeights << ", " << stateWeights << ", "
              << inputBiases << ", " << stateBiases << ", " << source.width << ", " << width << ", " << source.expression
              << ", state->memory + " << memorySize_ << ", " << buffer << ");\n";
        memorySize_ += lstm ? 2 * width : width;
    }

    /** @brief The output of the head of `type`, or nothing when the actor has none. */
    std::optional<Output> HeadOf(BlockType type) const
    {
        for (std::string const& name : model_.actor->outputs)
        {
            for (BlockSpec const& block : model_.actor->blocks)
            {
                if (block.name == name && block.type == type)
                {
                    return outputs_.at(name);
                }
            }
        }
        return std::nullopt;
    }

    Output RequireHead(BlockType type, std::size_t width) const
    {
        std::optional<Output> const head = HeadOf(type);
        if (!head || head->width != width)
        {
            throw PolicyExportError(std::string("export: the actor has no ") + schema::BlockTypeName(type) + " of "
                + std::to_string(width) + " outputs, which the actions of task.json need");
        }
        return *head;
    }

    /** @brief The C condition under which the component `axis` is active; empty when it always is. */
    std::string ActiveCondition(std::size_t axis) const
    {
        auto const found = activities_.find(axis);
        if (found == activities_.end())
        {
            return {};
        }
        heads::ComponentActivity const& activity = found->second;
        return "(double)observation[" + std::to_string(activity.feature) + "] " + (activity.above ? ">" : "<=") + " "
            + DoubleLiteral(activity.threshold, "an activity threshold");
    }

    /** @brief `statement` for the component `axis`, under its activity rule and `extra` when given. */
    void Assign(std::size_t axis, std::string const& value, std::string const& extra = {})
    {
        std::string condition = ActiveCondition(axis);
        if (!extra.empty())
        {
            condition = condition.empty() ? extra : "(" + condition + ") && (" + extra + ")";
        }
        body_ << "    ";
        if (!condition.empty())
        {
            body_ << "if (" << condition << ") ";
        }
        body_ << "action[" << axis << "] = " << value << ";\n";
    }

    /** @brief The deterministic action from the head outputs: heads::ActionDistribution::Mode. */
    void EmitAction()
    {
        heads::ActionHeads const& heads = model_.heads;
        body_ << "    /* The deterministic action: means, decisions and most likely allowed categories. */\n";
        for (std::size_t axis = 0; axis < model_.task->actionSize; ++axis)
        {
            body_ << "    action[" << axis << "] = 0.0f;\n";
        }
        if (!heads.gaussianAxes.empty())
        {
            Output const means = RequireHead(BlockType::GaussianHead, heads.gaussianAxes.size());
            for (std::size_t component = 0; component < heads.gaussianAxes.size(); ++component)
            {
                Assign(heads.gaussianAxes[component], means.expression + "[" + std::to_string(component) + "]");
            }
        }
        if (!heads.bernoulliAxes.empty())
        {
            Output const logits = RequireHead(BlockType::BernoulliHead, heads.bernoulliAxes.size());
            for (std::size_t component = 0; component < heads.bernoulliAxes.size(); ++component)
            {
                std::size_t const axis = heads.bernoulliAxes[component];
                bool const oneOnTie = std::find(heads.oneOnTie.begin(), heads.oneOnTie.end(), axis) != heads.oneOnTie.end();
                std::string const logit = logits.expression + "[" + std::to_string(component) + "]";
                Assign(axis, "1.0f", logit + (oneOnTie ? " >= 0.0f" : " > 0.0f"));
            }
        }
        EmitCategoricalActions();
    }

    void EmitCategoricalActions()
    {
        heads::ActionHeads const& heads = model_.heads;
        if (heads.categorical.empty())
        {
            return;
        }
        usesMode_ = true;
        std::size_t total = 0;
        for (heads::CategoricalComponent const& component : heads.categorical)
        {
            total += component.categories;
        }
        Output const logits = RequireHead(BlockType::CategoricalHead, total);
        std::size_t offset = 0;
        for (heads::CategoricalComponent const& component : heads.categorical)
        {
            std::string const mask =
                component.maskOffset ? "observation + " + std::to_string(*component.maskOffset) : std::string("0");
            Assign(component.axis, Name("mode") + "(" + logits.expression + " + " + std::to_string(offset) + ", " + mask
                + ", " + std::to_string(component.categories) + ")");
            offset += component.categories;
        }
    }

    bool Normalized() const noexcept { return model_.normalizer != nullptr && model_.normalizer->Enabled(); }

    // --- Assembly ----------------------------------------------------------------------------

    void WriteIntroduction(std::ostream& out) const
    {
        schema::TaskSchema const& task = *model_.task;
        out << "/*\n * " << lower_ << ": the trained policy of task '" << InComment(task.name)
            << "' as one self-contained C99 header.\n"
            << " * Generated by PPOStudio (ppokit-run export); do not edit: export again after a training.\n *\n"
            << " * Model: task '" << InComment(task.name) << "', policy sha256 " << model_.policySha256 << ", update "
            << model_.update << ".\n *\n"
            << " * Use: in exactly one source file,\n"
            << " *     #define " << upper_ << "_IMPLEMENTATION\n"
            << " *     #include \"this header\"\n"
            << " * then, with one " << lower_ << "_state per agent:\n"
            << " *     " << lower_ << "_reset(&state);                       at the start of every episode\n"
            << " *     " << lower_ << "_act(&state, observation, action);    once per step\n"
            << " * The action is the deterministic one (the mode of the distribution), as ppokit-run play.\n"
            << " * Needs <math.h> and <string.h> only (link with -lm); allocates nothing.\n *\n"
            << " * Numbers: the code repeats the float operations of the training library in the same order.\n"
            << " * Its actions equal those of the library bit for bit when compiled for the same processor\n"
            << " * family with the same C library (expf, tanhf, expm1f, erff of libm), without -ffast-math,\n"
            << " * and without fusing a multiply and an add (FMA): the pragmas below switch that off for GCC,\n"
            << " * Clang and MSVC; with another compiler pass -ffp-contract=off or its equivalent.\n *\n";
        WriteObservationNames(out);
        WriteActionNames(out);
        WriteNormalizationNote(out);
        out << " */\n";
    }

    void WriteObservationNames(std::ostream& out) const
    {
        schema::TaskSchema const& task = *model_.task;
        out << " * Observation: " << task.observation.size << " values.\n";
        for (schema::ObservationGroup const& group : task.observation.groups)
        {
            for (std::size_t entity = 0; entity < group.capacity; ++entity)
            {
                for (std::size_t feature = 0; feature < group.features; ++feature)
                {
                    std::string const name = feature < group.featureNames.size()
                        ? group.featureNames[feature] : "feature " + std::to_string(feature);
                    out << " *   [" << group.offset + entity * group.features + feature << "] " << InComment(group.name);
                    if (group.isSet)
                    {
                        out << "[" << entity << "]";
                    }
                    out << "." << InComment(name) << "\n";
                }
            }
        }
    }

    /** @brief What the component `axis` holds, from the head that produces it. */
    std::string FamilyOf(std::size_t axis, schema::ActionGroup const& group) const
    {
        heads::ActionHeads const& heads = model_.heads;
        if (std::find(heads.bernoulliAxes.begin(), heads.bernoulliAxes.end(), axis) != heads.bernoulliAxes.end())
        {
            return "a decision: 0 or 1";
        }
        for (heads::CategoricalComponent const& component : heads.categorical)
        {
            if (component.axis == axis)
            {
                std::string text = "a category number: 0 to " + std::to_string(component.categories - 1);
                if (component.maskOffset)
                {
                    text += ", allowed where observation[" + std::to_string(*component.maskOffset) + " + category] > 0.5";
                }
                return text;
            }
        }
        std::ostringstream text;
        text << "a continuous value, not clipped: clip it to " << group.lowerBound << " .. " << group.upperBound
             << " as the environment does";
        return text.str();
    }

    void WriteActionNames(std::ostream& out) const
    {
        schema::TaskSchema const& task = *model_.task;
        out << " *\n * Action: " << task.actionSize << " values.\n";
        for (schema::ActionGroup const& group : task.actions)
        {
            for (std::size_t component = 0; component < group.componentNames.size(); ++component)
            {
                std::size_t const axis = group.offset + component;
                out << " *   [" << axis << "] " << InComment(group.name) << "." << InComment(group.componentNames[component])
                    << "  (" << FamilyOf(axis, group);
                if (activities_.count(axis) != 0)
                {
                    out << "; 0 unless " << ActiveCondition(axis);
                }
                out << ")\n";
            }
        }
    }

    void WriteNormalizationNote(std::ostream& out) const
    {
        out << " *\n * Observation normalization: ";
        if (!Normalized())
        {
            out << "none (the networks read the observation as given).\n";
            return;
        }
        out << "baked in. Give the raw observation of the game: each normalized value is\n"
            << " * clamp((x - center) / scale, -clip, clip) with the statistics of the model.\n";
    }

    void WriteDeclarations(std::ostream& out) const
    {
        out << "#ifndef " << upper_ << "_POLICY_H\n#define " << upper_ << "_POLICY_H\n\n"
            << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
            << "/* Values of an observation, of an action, and of the memory of the recurrent blocks. */\n"
            << "#define " << upper_ << "_OBSERVATION_SIZE " << model_.task->observation.size << "\n"
            << "#define " << upper_ << "_ACTION_SIZE " << model_.task->actionSize << "\n"
            << "#define " << upper_ << "_MEMORY_SIZE " << memorySize_ << "\n\n"
            << "/* The update of the training this policy comes from, and the SHA-256 of its policy file. */\n"
            << "#define " << upper_ << "_POLICY_UPDATE " << model_.update << "\n"
            << "#define " << upper_ << "_POLICY_SHA256 \"" << model_.policySha256 << "\"\n\n"
            << "/* What the policy remembers from one step to the next (nothing for a policy without memory). */\n"
            << "typedef struct " << lower_ << "_state {\n    float memory[" << std::max<std::size_t>(memorySize_, 1)
            << "];\n} " << lower_ << "_state;\n\n"
            << "/* Forgets the episode: call it before the first step of every episode. */\n"
            << "void " << lower_ << "_reset(" << lower_ << "_state* state);\n\n"
            << "/* One decision: reads " << upper_ << "_OBSERVATION_SIZE values, writes " << upper_
            << "_ACTION_SIZE values. */\n"
            << "void " << lower_ << "_act(" << lower_ << "_state* state, const float* observation, float* action);\n\n"
            << "#ifdef __cplusplus\n}\n#endif\n\n#endif /* " << upper_ << "_POLICY_H */\n\n";
    }

    std::string Helpers() const
    {
        std::string helpers;
        if (usesDense_)
        {
            helpers += Replaced(ActivateHelper, "@leaky", FloatLiteral(graph::LeakyReluSlope, "the leaky relu slope"));
        }
        helpers += usesConvolution_ ? ConvolutionHelper : "";
        helpers += usesPool2d_ ? Pool2dHelper : "";
        helpers += usesPresence_ ? Replaced(PresenceHelper, "@flag", FlagThreshold) : "";
        helpers += usesEntityEncoder_ ? EntityEncoderHelper : "";
        helpers += usesAttention_ ? DotHelper : "";
        helpers += usesMaskedAttention_ ? MaskedAttentionHelper : "";
        helpers += usesSetAttention_ ? SetAttentionHelper : "";
        helpers += usesMaskedPool_ ? MaskedPoolHelper : "";
        helpers += usesLayerNorm_ ? LayerNormHelper : "";
        helpers += usesEmbedding_ ? EmbeddingHelper : "";
        helpers += usesGru_ || usesLstm_ ? RecurrentHelper : "";
        helpers += usesGru_ ? GruHelper : "";
        helpers += usesLstm_ ? LstmHelper : "";
        if (usesMode_)
        {
            helpers += Replaced(ModeHelper, "@flag", FlagThreshold);
        }
        return Expand(helpers);
    }

    /** @brief One constant per observation value, `literals` giving each of them. */
    template<typename Literal>
    void WriteValueTable(std::ostream& out, char const* type, std::string const& name, Literal const& literal) const
    {
        std::size_t const size = model_.task->observation.size;
        out << "static const " << type << " " << name << "[" << size << "] = {";
        for (std::size_t value = 0; value < size; ++value)
        {
            out << (value % LiteralsPerLine == 0 ? "\n    " : " ") << literal(value) << (value + 1 == size ? "" : ",");
        }
        out << "\n};\n";
    }

    /** @brief Index in Spec().features of the feature that transforms `value`, or Raw when it passes as it is. */
    std::size_t TransformOf(std::size_t value) const
    {
        core::ObservationNormalizer const& normalizer = *model_.normalizer;
        std::size_t const feature = normalizer.Spec().featureOf[value];
        bool const transformed = feature != core::ObservationNormalizationSpec::Raw && normalizer.Known(feature);
        return transformed ? feature : core::ObservationNormalizationSpec::Raw;
    }

    std::string NormalizedFlag(std::size_t value) const
    {
        return TransformOf(value) == core::ObservationNormalizationSpec::Raw ? "0" : "1";
    }

    std::string CenterLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return DoubleLiteral(feature == core::ObservationNormalizationSpec::Raw ? 0.0 : model_.normalizer->Center(feature),
            "a normalization center");
    }

    std::string ScaleLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return DoubleLiteral(feature == core::ObservationNormalizationSpec::Raw ? 1.0 : model_.normalizer->Scale(feature),
            "a normalization scale");
    }

    std::string ClipLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return DoubleLiteral(
            feature == core::ObservationNormalizationSpec::Raw ? 0.0 : model_.normalizer->Spec().features[feature].clip,
            "a normalization clip");
    }

    /** @brief Index of the presence flag of the entity of `value`, or -1 outside a masked set. */
    std::string PresenceLiteral(std::size_t value) const
    {
        std::size_t const presence = model_.normalizer->Spec().presenceOf[value];
        return presence == core::ObservationNormalizationSpec::Raw ? "-1" : std::to_string(presence);
    }

    /** @brief The tables and the function of core::ObservationNormalizer::Normalize, statistics included. */
    void WriteNormalization(std::ostream& out) const
    {
        std::string const size = upper_ + "_OBSERVATION_SIZE";
        out << "/* Observation normalization of the model: 1 where a value is transformed, then its center,\n"
               "   scale and clip, and the index of the presence flag of its entity (-1: always present). */\n";
        WriteValueTable(out, "unsigned char", Name("normalized"), MemberLiteral(&HeaderWriter::NormalizedFlag));
        WriteValueTable(out, "double", Name("center"), MemberLiteral(&HeaderWriter::CenterLiteral));
        WriteValueTable(out, "double", Name("scale"), MemberLiteral(&HeaderWriter::ScaleLiteral));
        WriteValueTable(out, "double", Name("clip"), MemberLiteral(&HeaderWriter::ClipLiteral));
        WriteValueTable(out, "int", Name("presence"), MemberLiteral(&HeaderWriter::PresenceLiteral));
        out << "\nstatic void " << Name("normalize") << "(const float* raw, float* normalized)\n{\n"
            << "    int value;\n    for (value = 0; value < " << size << "; ++value) {\n"
            << "        const int presence = " << Name("presence") << "[value];\n"
            << "        double scaled, clip;\n"
            << "        if (!" << Name("normalized") << "[value] || (presence >= 0 && !(raw[presence] > " << FlagThreshold
            << "))) {\n            normalized[value] = raw[value];\n            continue;\n        }\n"
            << "        clip = " << Name("clip") << "[value];\n"
            << "        scaled = ((double)raw[value] - " << Name("center") << "[value]) / " << Name("scale") << "[value];\n"
            << "        normalized[value] = (float)(scaled < -clip ? -clip : (clip < scaled ? clip : scaled));\n"
            << "    }\n}\n\n";
    }

    /** @brief Binds a member that gives the literal of one observation value, for WriteValueTable. */
    struct BoundLiteral final
    {
        HeaderWriter const* writer;
        std::string (HeaderWriter::*member)(std::size_t) const;
        std::string operator()(std::size_t value) const { return (writer->*member)(value); }
    };

    BoundLiteral MemberLiteral(std::string (HeaderWriter::*member)(std::size_t) const) const { return {this, member}; }

    void WriteImplementation(std::ostream& out) const
    {
        out << "#ifdef " << upper_ << "_IMPLEMENTATION\n#ifndef " << upper_ << "_IMPLEMENTATION_DONE\n#define " << upper_
            << "_IMPLEMENTATION_DONE\n\n#include <math.h>\n#include <string.h>\n\n"
            << ContractionOff << tables_.str() << "\n" << Helpers();
        if (Normalized())
        {
            WriteNormalization(out);
        }
        out << "void " << lower_ << "_reset(" << lower_ << "_state* state)\n{\n"
            << "    memset(state->memory, 0, sizeof(state->memory));\n}\n\n"
            << "void " << lower_ << "_act(" << lower_ << "_state* state, const float* observation, float* action)\n{\n";
        if (Normalized())
        {
            out << "    float input[" << upper_ << "_OBSERVATION_SIZE];\n";
        }
        else
        {
            out << "    const float* input = observation;\n";
        }
        out << locals_.str();
        if (usesIndex_)
        {
            out << "    int index;\n";
        }
        out << "    (void)state;\n    (void)input;\n";
        if (Normalized())
        {
            out << "    " << Name("normalize") << "(observation, input);\n";
        }
        out << body_.str() << "}\n" << ContractionRestore << "\n#endif /* " << upper_ << "_IMPLEMENTATION_DONE */\n#endif /* "
            << upper_ << "_IMPLEMENTATION */\n";
    }

    PolicyExportModel const& model_;
    std::string lower_;
    std::string upper_;
    std::map<std::size_t, heads::ComponentActivity> activities_;
    /** @brief Where the output of each emitted block is read, by block name. */
    std::map<std::string, Output> outputs_;
    std::ostringstream tables_;
    std::ostringstream locals_;
    std::ostringstream body_;
    /** @brief Values of the memory given to the recurrent blocks so far: the place of the next one. */
    std::size_t memorySize_ = 0;
    bool usesDense_ = false;
    bool usesLayerNorm_ = false;
    bool usesEmbedding_ = false;
    bool usesGru_ = false;
    bool usesLstm_ = false;
    bool usesMode_ = false;
    bool usesIndex_ = false;
    bool usesConvolution_ = false;
    bool usesPool2d_ = false;
    bool usesPresence_ = false;
    bool usesEntityEncoder_ = false;
    /** @brief A masked or a set attention: the dot product and the softmax they share. */
    bool usesAttention_ = false;
    bool usesMaskedAttention_ = false;
    bool usesSetAttention_ = false;
    bool usesMaskedPool_ = false;
};

void RequireExportable(schema::BlockNetworkSpec const& actor)
{
    std::vector<std::string> const unsupported = UnsupportedExportBlocks(actor);
    if (unsupported.empty())
    {
        return;
    }
    std::string list;
    for (std::string const& block : unsupported)
    {
        list += (list.empty() ? "" : ", ") + block;
    }
    throw PolicyExportError("export: the actor uses " + std::to_string(unsupported.size())
        + (unsupported.size() == 1 ? " block" : " blocks") + " the C export does not support: " + list
        + ". The C export writes: " + SupportedBlocks + ".");
}

void RequirePrefix(std::string const& prefix)
{
    if (!IsPolicyExportPrefix(prefix))
    {
        throw PolicyExportError("export: the name prefix '" + prefix
            + "' must be a C identifier in lower case (letters, digits, '_', not starting with a digit), e.g. 'pong'");
    }
}

PolicyExportModel ModelOf(PolicyExportSetup const& setup)
{
    PolicyExportModel model;
    model.task = setup.task;
    model.actor = &setup.graphs->actor;
    model.policySha256 = artifacts::Sha256OfFile(setup.policyFile);
    model.update = artifacts::ReadArtifactHeader(setup.policyFile).updates;
    model.prefix = setup.prefix;
    return model;
}

/** @brief Steps of the rollout of the team learner the policy is loaded into: it never samples. */
constexpr std::size_t ExportTeamSteps = 1;

std::string ExportTeam(PolicyExportSetup const& setup)
{
    graph::TeamGraphLearner learner(*setup.task, *setup.graphs, core::InferenceSettings(setup.settings),
        ExportTeamSteps, 1, setup.sequenceLength);
    learner.LoadPolicy(setup.policyFile, schema::ArtifactIdentityOf(*setup.task, *setup.graphs));
    PolicyExportModel model = ModelOf(setup);
    model.graph = &learner.Models().Actor();
    model.inputs = schema::MakeInputSlices(setup.graphs->actor, "actor", *setup.task);
    model.heads = learner.Models().Heads();
    model.normalizer = &learner.ObservationStatistics();
    return GeneratePolicyHeader(model);
}

std::string ExportSingle(PolicyExportSetup const& setup)
{
    graph::PolicyLayout layout = schema::MakePolicyLayout(*setup.graphs, *setup.task);
    PolicyExportModel model = ModelOf(setup);
    model.inputs = layout.actorInputs;
    model.heads = layout.heads;
    graph::GraphLearnerCore learner(schema::BuildGraph(setup.graphs->actor), schema::BuildGraph(setup.graphs->critic),
        std::move(layout), core::InferenceSettings(setup.settings), setup.task->observation.size,
        setup.task->actionSize);
    learner.SetSequenceLength(setup.sequenceLength);
    learner.LoadPolicy(setup.policyFile, schema::ArtifactIdentityOf(*setup.task, *setup.graphs));
    model.graph = &learner.Actor();
    model.normalizer = &learner.ObservationStatistics();
    return GeneratePolicyHeader(model);
}

} // namespace

bool IsPolicyExportPrefix(std::string_view prefix) noexcept
{
    if (prefix.empty() || (prefix[0] >= '0' && prefix[0] <= '9'))
    {
        return false;
    }
    for (char const letter : prefix)
    {
        bool const allowed = (letter >= 'a' && letter <= 'z') || (letter >= '0' && letter <= '9') || letter == '_';
        if (!allowed)
        {
            return false;
        }
    }
    return true;
}

std::vector<std::string> UnsupportedExportBlocks(schema::BlockNetworkSpec const& actor)
{
    std::vector<std::string> unsupported;
    for (BlockSpec const& block : actor.blocks)
    {
        if (!IsExported(block))
        {
            unsupported.push_back(DescribeBlock(block));
        }
    }
    return unsupported;
}

std::string GeneratePolicyHeader(PolicyExportModel const& model)
{
    if (model.task == nullptr || model.actor == nullptr || model.graph == nullptr)
    {
        throw std::invalid_argument("policy export: a task, an actor and its graph are required");
    }
    RequirePrefix(model.prefix);
    RequireExportable(*model.actor);
    return HeaderWriter(model).Write();
}

std::string ExportPolicyHeader(PolicyExportSetup const& setup)
{
    if (setup.task == nullptr || setup.graphs == nullptr)
    {
        throw std::invalid_argument("policy export: a task and its networks are required");
    }
    RequirePrefix(setup.prefix);
    RequireExportable(setup.graphs->actor);
    return setup.task->maximumAgents > 1 ? ExportTeam(setup) : ExportSingle(setup);
}

} // namespace ppokit::tools
