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

#include "policy_export_companions.hpp"
#include "policy_export_computation.hpp"

#include "ppokit/artifacts/artifact.hpp"
#include "ppokit/artifacts/sha256.hpp"
#include "ppokit/graph/graph_learner.hpp"
#include "ppokit/graph/team_graph_learner.hpp"
#include "ppokit/schema/action_commands.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <optional>
#include <sstream>

namespace ppokit::tools {

namespace {

using detail::AsFloating;
using detail::InComment;
using detail::PolicyDoubleLiteral;
using detail::Replaced;
using detail::UpperCase;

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
    float y;
    switch (activation) {
    case @p_priv_relu:
        y = (x > 0.0f) ? x : 0.0f;
        break;
    case @p_priv_tanh:
        y = tanhf(x);
        break;
    case @p_priv_elu:
        y = (x > 0.0f) ? x : expm1f(x);
        break;
    case @p_priv_leaky_relu:
        y = (x > 0.0f) ? x : (@leaky * x);
        break;
    case @p_priv_gelu:
        y = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
        break;
    case @p_priv_sigmoid:
        y = 1.0f / (1.0f + expf(-x));
        break;
    case @p_priv_identity:
    default:
        y = x;
        break;
    }
    return y;
}

/* y = activation(W x + b), W [outputs x inputs]: the bias first, then the terms in input order. */
static void @p_priv_dense(const float* weights, const float* biases, size_t inputs, size_t outputs,
    int activation, const float* input, float* output)
{
    for (size_t out = 0U; out < outputs; ++out) {
        const float* row = &weights[out * inputs];
        float sum = biases[out];
        for (size_t in = 0U; in < inputs; ++in) {
            sum += row[in] * input[in];
        }
        output[out] = @p_priv_activate(activation, sum);
    }
}

)";

constexpr char LayerNormHelper[] = R"(/* y = gain * (x - mean) / sqrt(variance + epsilon) + bias over the values of one vector. */
static void @p_priv_layer_norm(const float* gain, const float* bias, float epsilon, size_t width,
    const float* input, float* output)
{
    const float count = (float)width;
    float sum = 0.0f;
    float squares = 0.0f;
    float mean;
    float deviation;
    for (size_t index = 0U; index < width; ++index) {
        sum += input[index];
    }
    mean = sum / count;
    for (size_t index = 0U; index < width; ++index) {
        const float centred = input[index] - mean;
        output[index] = centred;
        squares += centred * centred;
    }
    deviation = sqrtf((squares / count) + epsilon);
    for (size_t index = 0U; index < width; ++index) {
        const float normalized = output[index] / deviation;
        output[index] = (gain[index] * normalized) + bias[index];
    }
}

)";

constexpr char EmbeddingHelper[] = R"(/* The learned vector of each category number. False when a value is not the number of a category. */
static bool @p_priv_embedding(const float* table, size_t features, size_t categories, size_t width,
    const float* input, float* output)
{
    bool valid = true;
    for (size_t feature = 0U; feature < features; ++feature) {
        const float value = input[feature];
        size_t category = 0U;
        if ((value >= 0.0f) && (value < (float)categories)) {
            category = (size_t)value;
            if ((float)category < value) {
                valid = false; /* a fraction */
            }
        } else {
            valid = false;
        }
        (void)memcpy(&output[feature * width], &table[((feature * categories) + category) * width],
            width * sizeof(float));
    }
    return valid;
}

)";

constexpr char RecurrentHelper[] = R"(static float @p_priv_gate(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

/* b + W x for one output of a tensor of `width` inputs: the bias first, then the terms in order. */
static float @p_priv_affine(const float* weights, const float* biases, size_t out, const float* values,
    size_t width)
{
    const float* row = &weights[out * width];
    float sum = biases[out];
    for (size_t in = 0U; in < width; ++in) {
        sum += row[in] * values[in];
    }
    return sum;
}

)";

constexpr char GruHelper[] = R"(/* GRU (PyTorch convention): `memory` holds h, replaced by the next state, which is the output. */
static void @p_priv_gru(const float* wx, const float* wh, const float* bx, const float* bh, size_t inputs,
    size_t width, const float* input, float* memory, float* output)
{
    for (size_t unit = 0U; unit < width; ++unit) {
        const size_t second = width + unit;
        const size_t third = (2U * width) + unit;
        const float reset = @p_priv_gate(@p_priv_affine(wx, bx, unit, input, inputs)
            + @p_priv_affine(wh, bh, unit, memory, width));
        const float update = @p_priv_gate(@p_priv_affine(wx, bx, second, input, inputs)
            + @p_priv_affine(wh, bh, second, memory, width));
        const float state_candidate = @p_priv_affine(wh, bh, third, memory, width);
        const float candidate =
            tanhf(@p_priv_affine(wx, bx, third, input, inputs) + (reset * state_candidate));
        output[unit] = ((1.0f - update) * candidate) + (update * memory[unit]);
    }
    (void)memcpy(memory, output, width * sizeof(float));
}

)";

constexpr char LstmHelper[] = R"(/* LSTM (PyTorch convention): `memory` holds h then the cell c, replaced by the next ones; the output is h. */
static void @p_priv_lstm(const float* wx, const float* wh, const float* bx, const float* bh, size_t inputs,
    size_t width, const float* input, float* memory, float* output)
{
    float* cells = &memory[width];
    for (size_t unit = 0U; unit < width; ++unit) {
        const size_t second = width + unit;
        const size_t third = (2U * width) + unit;
        const size_t fourth = (3U * width) + unit;
        const float in = @p_priv_gate(@p_priv_affine(wx, bx, unit, input, inputs)
            + @p_priv_affine(wh, bh, unit, memory, width));
        const float forget = @p_priv_gate(@p_priv_affine(wx, bx, second, input, inputs)
            + @p_priv_affine(wh, bh, second, memory, width));
        const float candidate = tanhf(@p_priv_affine(wx, bx, third, input, inputs)
            + @p_priv_affine(wh, bh, third, memory, width));
        const float out = @p_priv_gate(@p_priv_affine(wx, bx, fourth, input, inputs)
            + @p_priv_affine(wh, bh, fourth, memory, width));
        const float cell = (forget * cells[unit]) + (in * candidate);
        cells[unit] = cell;
        output[unit] = out * tanhf(cell);
    }
    (void)memcpy(memory, output, width * sizeof(float));
}

)";

constexpr char PresenceHelper[] = R"(/* The presence of each entity of a set: its mask feature above the flag threshold. */
static void @p_priv_presence(const float* set, size_t capacity, size_t width, size_t feature, bool* mask)
{
    for (size_t entity = 0U; entity < capacity; ++entity) {
        mask[entity] = set[(entity * width) + feature] > @flag;
    }
}

)";

constexpr char EntityEncoderHelper[] = R"(/* The dense layer of every present entity (every entity with `encode_absent`); the others are zeros. */
static void @p_priv_entity_encoder(const float* weights, const float* biases, size_t capacity, size_t features,
    size_t width, int activation, bool encode_absent, const float* set, const bool* mask, float* output)
{
    (void)memset(output, 0, capacity * width * sizeof(float));
    for (size_t entity = 0U; entity < capacity; ++entity) {
        if (encode_absent || mask[entity]) {
            @p_priv_dense(weights, biases, features, width, activation, &set[entity * features],
                &output[entity * width]);
        }
    }
}

)";

constexpr char DotHelper[] = R"(/* The terms of a dot product added in order. */
static float @p_priv_dot(const float* left, const float* right, size_t width)
{
    float sum = 0.0f;
    for (size_t index = 0U; index < width; ++index) {
        sum += left[index] * right[index];
    }
    return sum;
}

/* The softmax of `scores` over the entities `mask` keeps (all with `every`), shifted by the largest. */
static void @p_priv_softmax(float* scores, const bool* mask, bool every, size_t capacity, float largest)
{
    float denominator = 0.0f;
    for (size_t entity = 0U; entity < capacity; ++entity) {
        if (every || mask[entity]) {
            scores[entity] = expf(scores[entity] - largest);
            denominator += scores[entity];
        }
    }
    for (size_t entity = 0U; entity < capacity; ++entity) {
        if (every || mask[entity]) {
            scores[entity] /= denominator;
        }
    }
}

)";

constexpr char MaskedAttentionHelper[] = R"(/* One query over a set: softmax(q . k / sqrt(width)) over the present entities, zeros for none;
   with `filled`, every entity, an absent one with `fill` added to its score. `weights`: capacity values. */
static void @p_priv_masked_attention(size_t capacity, size_t width, bool filled, float fill, const float* query,
    const float* keys, const float* set, const bool* mask, float* weights, float* output)
{
    const float root = sqrtf((float)width);
    const float scale = 1.0f / root;
    float largest = 0.0f;
    bool any = false;
    (void)memset(weights, 0, capacity * sizeof(float));
    for (size_t entity = 0U; entity < capacity; ++entity) {
        if (filled || mask[entity]) {
            float score = @p_priv_dot(query, &keys[entity * width], width);
            if (filled) {
                score /= root;
                if (!mask[entity]) {
                    score += fill;
                }
            } else {
                score *= scale;
            }
            weights[entity] = score;
            if ((!any) || (largest < score)) {
                largest = score;
            }
            any = true;
        }
    }
    (void)memset(output, 0, width * sizeof(float));
    if (any) {
        @p_priv_softmax(weights, mask, filled, capacity, largest);
        for (size_t entity = 0U; entity < capacity; ++entity) {
            if (filled || mask[entity]) {
                for (size_t d = 0U; d < width; ++d) {
                    output[d] += weights[entity] * set[(entity * width) + d];
                }
            }
        }
    }
}

)";

constexpr char MaskedPoolHelper[] = R"(/* Mean or maximum (`maximum`) of each feature over the present entities; `fill` (0 unless a maximum
   has a fill value) for a set without any, and the start of a maximum with a fill value (`filled`). */
static void @p_priv_masked_pool(size_t capacity, size_t width, bool maximum, bool filled, float fill,
    const float* set, const bool* mask, float* output)
{
    for (size_t d = 0U; d < width; ++d) {
        float value = maximum ? fill : 0.0f;
        size_t present = 0U;
        for (size_t entity = 0U; entity < capacity; ++entity) {
            if (mask[entity]) {
                const float x = set[(entity * width) + d];
                if (!maximum) {
                    value += x;
                } else if (((!filled) && (present == 0U)) || (value < x)) {
                    value = x;
                } else {
                    /* `value` stays the maximum */
                }
                ++present;
            }
        }
        if (present == 0U) {
            value = fill;
        } else if (!maximum) {
            value /= (float)present;
        } else {
            /* `value` is the maximum */
        }
        output[d] = value;
    }
}

)";

constexpr char SetAttentionHelper[] = R"(/* W x for one entity: each output adds its terms in input order. */
static void @p_priv_project(const float* weights, const float* entity, size_t width, float* output)
{
    for (size_t unit = 0U; unit < width; ++unit) {
        output[unit] = @p_priv_dot(&weights[unit * width], entity, width);
    }
}

/* What one present entity reads from the set: its weights over the present entities, then their values. */
static void @p_priv_set_read(size_t capacity, size_t width, float scale, const float* query, const float* keys,
    const float* values, const bool* mask, float* weights, float* output)
{
    float largest = 0.0f;
    bool any = false;
    for (size_t read = 0U; read < capacity; ++read) {
        if (mask[read]) {
            weights[read] = @p_priv_dot(query, &keys[read * width], width) * scale;
            if ((!any) || (largest < weights[read])) {
                largest = weights[read];
            }
            any = true;
        }
    }
    @p_priv_softmax(weights, mask, false, capacity, largest);
    for (size_t read = 0U; read < capacity; ++read) {
        if (mask[read]) {
            for (size_t d = 0U; d < width; ++d) {
                output[d] += weights[read] * values[(read * width) + d];
            }
        }
    }
}

/* Self-attention between the present entities of a set (absent ones: zeros); `residual` adds each entity.
   `scratch`: queries, keys and values of the set, then one row of weights (3 x capacity x width + capacity). */
static void @p_priv_set_attention(const float* wq, const float* wk, const float* wv, size_t capacity, size_t width,
    bool residual, const float* set, const bool* mask, float* scratch, float* output)
{
    const size_t size = capacity * width;
    const float scale = 1.0f / sqrtf((float)width);
    float* queries = &scratch[0U];
    float* keys = &scratch[size];
    float* values = &scratch[2U * size];
    float* weights = &scratch[3U * size];
    (void)memset(scratch, 0, ((3U * size) + capacity) * sizeof(float));
    for (size_t read = 0U; read < capacity; ++read) {
        if (mask[read]) {
            const float* entity = &set[read * width];
            @p_priv_project(wq, entity, width, &queries[read * width]);
            @p_priv_project(wk, entity, width, &keys[read * width]);
            @p_priv_project(wv, entity, width, &values[read * width]);
        }
    }
    (void)memset(output, 0, size * sizeof(float));
    for (size_t reader = 0U; reader < capacity; ++reader) {
        if (mask[reader]) {
            float* out = &output[reader * width];
            @p_priv_set_read(capacity, width, scale, &queries[reader * width], keys, values, mask, weights, out);
            if (residual) {
                for (size_t d = 0U; d < width; ++d) {
                    out[d] = set[(reader * width) + d] + out[d];
                }
            }
        }
    }
}

)";

constexpr char ConvolutionHelper[] = R"(/* The channels of a convolution between their padding: `top` rows of zeros above (and below, up to
   `padded_height`), each row between `left` and `right` values: zeros, or the other end of the row. */
static void @p_priv_pad(const float* input, size_t channels, size_t height, size_t width, size_t top,
    size_t padded_height, size_t left, size_t right, bool circular, float* padded)
{
    const size_t padded_width = left + width + right;
    (void)memset(padded, 0, channels * padded_height * padded_width * sizeof(float));
    for (size_t channel = 0U; channel < channels; ++channel) {
        for (size_t line = 0U; line < height; ++line) {
            const float* row = &input[((channel * height) + line) * width];
            float* target = &padded[((channel * padded_height) + top + line) * padded_width];
            (void)memcpy(&target[left], row, width * sizeof(float));
            if (circular) {
                for (size_t index = 0U; index < left; ++index) {
                    target[index] = row[(width - left) + index];
                }
                for (size_t index = 0U; index < right; ++index) {
                    target[left + width + index] = row[index];
                }
            }
        }
    }
}

/* y[f][i][j] = activation(b[f] + the terms W[f][c][u][v] x[c][i * stride + u][j * stride + v]), added
   channel after channel, kernel row after kernel row, kernel column after kernel column (a conv1d: one row). */
static void @p_priv_convolve(const float* weights, const float* biases, size_t channels, size_t padded_height,
    size_t padded_width, size_t filters, size_t kernel_height, size_t kernel_width, size_t stride,
    size_t output_height, size_t output_width, int activation, const float* padded, float* output)
{
    for (size_t filter = 0U; filter < filters; ++filter) {
        for (size_t line = 0U; line < output_height; ++line) {
            for (size_t column = 0U; column < output_width; ++column) {
                float sum = biases[filter];
                for (size_t channel = 0U; channel < channels; ++channel) {
                    const float* grid = &padded[channel * padded_height * padded_width];
                    const float* kernel =
                        &weights[((filter * channels) + channel) * kernel_height * kernel_width];
                    for (size_t u = 0U; u < kernel_height; ++u) {
                        const float* row = &grid[(((line * stride) + u) * padded_width) + (column * stride)];
                        for (size_t v = 0U; v < kernel_width; ++v) {
                            sum += kernel[(u * kernel_width) + v] * row[v];
                        }
                    }
                }
                output[(((filter * output_height) + line) * output_width) + column] =
                    @p_priv_activate(activation, sum);
            }
        }
    }
}

)";

constexpr char Pool2dHelper[] = R"(/* The maximum (the first value that reaches it) or the mean of each `kernel` x `kernel` window of every grid. */
static void @p_priv_pool2d(size_t channels, size_t height, size_t width, size_t kernel, size_t stride,
    size_t output_height, size_t output_width, bool maximum, const float* input, float* output)
{
    const size_t count = kernel * kernel;
    const float area = (float)count;
    for (size_t channel = 0U; channel < channels; ++channel) {
        const float* grid = &input[channel * height * width];
        for (size_t line = 0U; line < output_height; ++line) {
            for (size_t column = 0U; column < output_width; ++column) {
                const float* window = &grid[(line * stride * width) + (column * stride)];
                float best = window[0];
                float sum = 0.0f;
                for (size_t u = 0U; u < kernel; ++u) {
                    for (size_t v = 0U; v < kernel; ++v) {
                        const float x = window[(u * width) + v];
                        if (!maximum) {
                            sum += x;
                        } else if (x > best) {
                            best = x;
                        } else {
                            /* `best` stays the maximum */
                        }
                    }
                }
                output[(((channel * output_height) + line) * output_width) + column] =
                    maximum ? best : (sum / area);
            }
        }
    }
}

)";

constexpr char ModeHelper[] = R"(/* The allowed category of largest logit, the first one on a tie; `categories` when the mask allows none. */
static size_t @p_priv_mode(const float* logits, const float* mask, size_t categories)
{
    size_t best = categories;
    for (size_t category = 0U; category < categories; ++category) {
        if ((mask == NULL) || (mask[category] > @flag)) {
            if ((best == categories) || (logits[category] > logits[best])) {
                best = category;
            }
        }
    }
    return best;
}

)";

constexpr char NormalizeHelper[] = R"(
static void @p_priv_normalize(const float* raw, float* values)
{
    for (size_t index = 0U; index < (size_t)@size; ++index) {
        const size_t flag = @p_priv_present_at[index];
        const bool present = (flag >= (size_t)@size) || (raw[flag] > @flag);
        values[index] = raw[index];
        if (@p_priv_normalized[index] && present) {
            const double limit = @p_priv_clip_at[index];
            double scaled = ((double)raw[index] - @p_priv_center[index]) / @p_priv_scale[index];
            if (scaled < -limit) {
                scaled = -limit;
            } else if (limit < scaled) {
                scaled = limit;
            } else {
                /* within the bounds */
            }
            values[index] = (float)scaled;
        }
    }
}

)";

constexpr char ClipHelper[] = R"(/* `value` between the bounds of task.json, as the environment clips it. */
static float @p_priv_clip(float value, float low, float high)
{
    float clipped = value;
    if (value < low) {
        clipped = low;
    } else if (high < value) {
        clipped = high;
    } else {
        /* within the bounds */
    }
    return clipped;
}

)";

constexpr char SquashHelper[] = R"(/* The command between the bounds of task.json: low + (high - low) (tanh(value) + 1) / 2. */
static float @p_priv_squash(float value, float low, float high)
{
    return @p_priv_clip(low + ((high - low) * (0.5f * (tanhf(value) + 1.0f))), low, high);
}

)";

/** @brief Written in every header: a refused observation and a refused network output are found with it. */
constexpr char FiniteHelper[] = R"(/* Whether no value is infinite or not a number (NaN fails both comparisons). */
static bool @p_priv_finite(const float* values, size_t count)
{
    bool finite = true;
    for (size_t index = 0U; index < count; ++index) {
        if (!((values[index] >= -FLT_MAX) && (values[index] <= FLT_MAX))) {
            finite = false;
        }
    }
    return finite;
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
        if (model_.computation != nullptr)
        {
            WriteComputations(*model_.computation);
        }
        CountSurroundings();
        std::ostringstream header;
        WriteIntroduction(header);
        WriteDeclarations(header);
        WriteImplementation(header);
        return header.str();
    }

    /** @brief Memory and operations of the header, once written. */
    PolicyExportCost const& Cost() const noexcept { return cost_; }

private:
    /** @brief The statements of a decision are inside `if (status == OK) { ... }`. */
    static constexpr char Indent[] = "        ";
    /** @brief Sizes on a 32-bit processor (IEEE 754 numbers, 32-bit size_t). */
    static constexpr std::size_t FloatBytes = 4;
    static constexpr std::size_t DoubleBytes = 8;
    static constexpr std::size_t IndexBytes = 4;
    static constexpr std::size_t FlagBytes = 1;

    /**
     * @brief Where the output of an emitted block is read: an array and the index of its first
     *        value and, for a set, the name of its presence mask (`bool[capacity]`).
     */
    struct Output final
    {
        std::string array;
        std::size_t offset = 0;
        /** @brief Values of a vector; values of each entity of a set. */
        std::size_t width = 0;
        std::size_t capacity = 1;
        std::string mask;

        /** @brief The C expression of value `index`. */
        std::string Element(std::size_t index) const { return array + "[" + Count(offset + index) + "]"; }
        /** @brief The C expression of a pointer to value `index`. */
        std::string Pointer(std::size_t index = 0) const
        {
            return offset + index == 0 ? array : "&" + Element(index);
        }
    };

    std::string Name(std::string const& suffix) const { return lower_ + "_priv_" + suffix; }
    std::string Expand(std::string text) const
    {
        text = Replaced(std::move(text), LowerMark, lower_);
        return Replaced(std::move(text), UpperMark, upper_);
    }

    static std::string Count(std::size_t value) { return std::to_string(value) + "U"; }
    static char const* Flag(bool value) noexcept { return value ? "true" : "false"; }
    static Output Place(std::string const& array, std::size_t width) { return {array, 0, width, 1, {}}; }

    /** @brief A call of the helper `name` in the function that decides. */
    void Call(char const* name, std::vector<std::string> const& arguments)
    {
        body_ << Indent << Name(name) << "(";
        for (std::size_t index = 0; index < arguments.size(); ++index)
        {
            body_ << (index == 0 ? "" : ", ") << arguments[index];
        }
        body_ << ");\n";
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
                    << detail::PolicyFloatLiteral(parameter.value[index], "block '" + blockName + "'")
                    << (index + 1 == parameter.value.size() ? "" : ",");
        }
        tables_ << "\n};\n";
        cost_.constantBytes += parameter.value.size() * FloatBytes;
        cost_.blocks.back().parameters += parameter.value.size();
        return name;
    }

    /** @brief Declares the local buffer of a block output; returns its name. */
    std::string Buffer(std::string const& name, std::size_t width)
    {
        locals_ << Indent << "float " << name << "[" << width << "];\n";
        cost_.stackBytes += width * FloatBytes;
        return name;
    }

    /** @brief Declares the presence mask of a set of `capacity` entities; returns its name. */
    std::string MaskBuffer(std::string const& name, std::size_t capacity)
    {
        locals_ << Indent << "bool " << name << "[" << capacity << "];\n";
        cost_.stackBytes += capacity * FlagBytes;
        return name;
    }

    void Comment(BlockSpec const& block)
    {
        body_ << Indent << "/* " << InComment(DescribeBlock(block)) << " */\n";
    }

    void EmitBlock(std::size_t index)
    {
        BlockSpec const& block = model_.actor->blocks[index];
        cost_.blocks.push_back({DescribeBlock(block), 0, {}});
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
            EmitMaskedAttention(block, buffer);
            break;
        case BlockType::MaskedPool:
            EmitMaskedPool(block, Buffer(buffer, block.output.width));
            break;
        default:
            throw PolicyExportError("export: block " + DescribeBlock(block) + " is not supported");
        }
        outputs_[block.name] = Place(buffer, block.output.width);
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
        Output output{Normalized() ? "input" : "observation", slice.offset, block.output.width, 1, {}};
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
        Call("presence", {output.Pointer(), Count(output.capacity), Count(output.width), Count(*slice.maskFeature),
            output.mask});
        return output;
    }

    /** @brief A block whose output is a set: its values and its presence mask. */
    Output EmitSetBlock(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        Output output{Buffer(buffer, block.output.Size()), 0, block.output.width, block.output.capacity, {}};
        switch (block.type)
        {
        case BlockType::ConcatSets:
            output.mask = EmitConcatSets(block, buffer, output);
            break;
        case BlockType::EntityEncoder:
            output.mask = EmitEntityEncoder(index, block, output.array);
            break;
        case BlockType::SetAttention:
            output.mask = EmitSetAttention(index, block, buffer, output.array);
            break;
        case BlockType::Select:
            output.mask = EmitSelectOfASet(block, output);
            break;
        default:
            throw PolicyExportError("export: block " + DescribeBlock(block) + " is not supported");
        }
        return output;
    }

    /** @brief The sets one after the other, and their masks: graph::ConcatSetsNode. */
    std::string EmitConcatSets(BlockSpec const& block, std::string const& buffer, Output const& values)
    {
        std::string const mask = MaskBuffer(buffer + "_mask", block.output.capacity);
        std::size_t entities = 0;
        for (std::size_t port = 0; port < block.sources.size(); ++port)
        {
            Output const& source = Source(block, port);
            Copy(values.Pointer(entities * block.output.width), source.Pointer(), source.capacity * source.width);
            body_ << Indent << "(void)memcpy(" << Place(mask, 0).Pointer(entities) << ", " << source.mask << ", "
                  << Count(source.capacity) << " * sizeof(bool));\n";
            entities += source.capacity;
        }
        return mask;
    }

    /** @brief The same columns of every entity: graph::SelectNode; the mask is the input's. */
    std::string EmitSelectOfASet(BlockSpec const& block, Output const& values)
    {
        Output const& source = Source(block, 0);
        auto const column = [](Output const& set, std::size_t index) {
            return set.array + "[(entity * " + Count(set.width) + ") + " + Count(set.offset + index) + "]";
        };
        body_ << Indent << "for (size_t entity = 0U; entity < " << Count(source.capacity) << "; ++entity) {\n";
        for (std::size_t index = 0; index < block.indices.size(); ++index)
        {
            body_ << Indent << "    " << column(values, index) << " = " << column(source, block.indices[index]) << ";\n";
        }
        body_ << Indent << "}\n";
        return source.mask;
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
        Call("entity_encoder", {weights, biases, Count(source.capacity), Count(source.width), Count(block.output.width),
            Name(ActivationName(block.activation)), Flag(block.encodeAbsent), source.Pointer(), source.mask, values});
        CountDense(source.width, block.output.width, block.activation, source.capacity);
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
        Call("set_attention", {queries, keys, projections, Count(source.capacity), Count(source.width),
            Flag(block.residual), source.Pointer(), source.mask, scratch, values});
        PolicyExportOperations& operations = Operations();
        std::size_t const size = source.capacity * source.width;
        std::size_t const pairs = source.capacity * source.capacity;
        CountProducts(3 * size * source.width + 2 * pairs * source.width);
        operations.multiplications += pairs;
        operations.additions += block.residual ? size : 0;
        operations.divisions += 1;
        operations.functions["sqrtf"] += 1;
        CountSoftmax(source.capacity, source.capacity);
        return source.mask;
    }

    /** @brief One query over a set (graph::MaskedAttention): masked, or with a fill value. */
    void EmitMaskedAttention(BlockSpec const& block, std::string const& name)
    {
        std::string const buffer = Buffer(name, block.output.width);
        usesAttention_ = true;
        usesMaskedAttention_ = true;
        Output const& query = Source(block, 0);
        Output const& set = Source(block, 1);
        Output const& keys = block.keys ? Source(block, 2) : set;
        std::string const weights = Buffer(name + "_weights", set.capacity);
        Call("masked_attention", {Count(set.capacity), Count(set.width), Flag(block.maskFill.has_value()),
            FillLiteral(block), query.Pointer(), keys.Pointer(), set.Pointer(), set.mask, weights, buffer});
        PolicyExportOperations& operations = Operations();
        CountProducts(2 * set.capacity * set.width);
        // With a fill value a score is divided by the root, and the fill added for an absent entity.
        (block.maskFill ? operations.divisions : operations.multiplications) += set.capacity;
        operations.additions += block.maskFill ? set.capacity : 0;
        operations.divisions += 1;
        operations.functions["sqrtf"] += 1;
        CountSoftmax(set.capacity, 1);
    }

    /** @brief Mean or maximum over the present entities (graph::MaskedPool). */
    void EmitMaskedPool(BlockSpec const& block, std::string const& buffer)
    {
        usesMaskedPool_ = true;
        Output const& set = Source(block, 0);
        bool const maximum = block.pool == graph::PoolMode::Max;
        Call("masked_pool", {Count(set.capacity), Count(set.width), Flag(maximum), Flag(block.maskFill.has_value()),
            FillLiteral(block), set.Pointer(), set.mask, buffer});
        Operations().additions += maximum ? 0 : set.capacity * set.width;
        Operations().divisions += maximum ? 0 : set.width;
    }

    /** @brief The fill value of a block ("mask_fill"), 0 without one. */
    std::string FillLiteral(BlockSpec const& block) const
    {
        return detail::PolicyFloatLiteral(block.maskFill.value_or(0.F), "mask_fill of block '" + block.name + "'");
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
        Call("pad", {source.Pointer(), Count(channels), Count(height), Count(width), Count(top), Count(paddedHeight),
            Count(left), Count(right), Flag(horizontal == graph::ConvPadding::Circular), padded});
        Call("convolve", {weights, biases, Count(channels), Count(paddedHeight), Count(left + width + right),
            Count(convolution.filters), Count(kernelHeight), Count(convolution.kernel), Count(convolution.stride),
            Count(outputHeight), Count(outputWidth), Name(ActivationName(block.activation)), padded, buffer});
        CountDense(channels * kernelHeight * convolution.kernel, block.output.width, block.activation);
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
        bool const maximum = block.pool == graph::PoolMode::Max;
        Call("pool2d", {Count(grid.channels), Count(grid.height), Count(grid.width), Count(grid.kernel),
            Count(grid.stride), Count(outputHeight), Count(outputWidth), Flag(maximum), Source(block, 0).Pointer(),
            buffer});
        Operations().additions += maximum ? 0 : block.output.width * grid.kernel * grid.kernel;
        Operations().divisions += maximum ? 0 : block.output.width;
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
        DenseCall(weights, biases, source.width, block.output.width, activation, source.Pointer(), buffer);
    }

    void DenseCall(std::string const& weights, std::string const& biases, std::size_t inputs, std::size_t outputs,
        graph::Activation activation, std::string const& input, std::string const& output)
    {
        Call("dense", {weights, biases, Count(inputs), Count(outputs), Name(ActivationName(activation)), input, output});
        CountDense(inputs, outputs, activation);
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
            DenseCall(weights, biases, previous.width, block.width, block.activation, previous.Pointer(), output);
            previous = Place(output, block.width);
        }
        outputs_[block.name] = previous;
    }

    void Copy(std::string const& target, std::string const& source, std::size_t count)
    {
        body_ << Indent << "(void)memcpy(" << target << ", " << source << ", " << Count(count) << " * sizeof(float));\n";
    }

    void EmitConcat(BlockSpec const& block, std::string const& buffer)
    {
        std::size_t offset = 0;
        for (std::size_t port = 0; port < block.sources.size(); ++port)
        {
            Output const& source = Source(block, port);
            Copy(Place(buffer, 0).Pointer(offset), source.Pointer(), source.width);
            offset += source.width;
        }
    }

    void EmitSelect(BlockSpec const& block, std::string const& buffer)
    {
        Output const& source = Source(block, 0);
        for (std::size_t index = 0; index < block.indices.size(); ++index)
        {
            body_ << Indent << Place(buffer, 0).Element(index) << " = " << source.Element(block.indices[index]) << ";\n";
        }
    }

    /** @brief in1 + in2 + ...: the first vector copied, the others added in port order. */
    void EmitAdd(BlockSpec const& block, std::string const& buffer)
    {
        Copy(buffer, Source(block, 0).Pointer(), block.output.width);
        for (std::size_t port = 1; port < block.sources.size(); ++port)
        {
            Output const& source = Source(block, port);
            std::string const first = source.offset == 0 ? std::string() : Count(source.offset) + " + ";
            body_ << Indent << "for (size_t index = 0U; index < " << Count(block.output.width) << "; ++index) {\n"
                  << Indent << "    " << buffer << "[index] += " << source.array << "[" << first << "index];\n"
                  << Indent << "}\n";
            Operations().additions += block.output.width;
        }
    }

    void EmitLayerNorm(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesLayerNorm_ = true;
        std::vector<graph::Parameter*> const parameters = ParametersOf(block);
        std::string const gain = Table(index, 0, *parameters.at(0), block.output.width);
        std::string const bias = Table(index, 1, *parameters.at(1), block.output.width);
        std::size_t const width = block.output.width;
        Call("layer_norm", {gain, bias, detail::PolicyFloatLiteral(block.epsilon, "epsilon of block '" + block.name + "'"),
            Count(width), Source(block, 0).Pointer(), buffer});
        Operations().additions += 4 * width + 1;
        Operations().multiplications += 2 * width;
        Operations().divisions += width + 2;
        Operations().functions["sqrtf"] += 1;
    }

    void EmitEmbedding(std::size_t index, BlockSpec const& block, std::string const& buffer)
    {
        usesEmbedding_ = true;
        Output const& source = Source(block, 0);
        std::string const table =
            Table(index, 0, *ParametersOf(block).at(0), source.width * block.categories * block.width);
        body_ << Indent << "if (!" << Name("embedding") << "(" << table << ", " << Count(source.width) << ", "
              << Count(block.categories) << ", " << Count(block.width) << ", " << source.Pointer() << ", " << buffer
              << ")) {\n" << Indent << "    status = " << upper_ << "_BAD_INPUT;\n" << Indent << "}\n";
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
        Call(lstm ? "lstm" : "gru", {inputWeights, stateWeights, inputBiases, stateBiases, Count(source.width),
            Count(width), source.Pointer(), Place("memory", 0).Pointer(memorySize_), buffer});
        PolicyExportOperations& operations = Operations();
        CountProducts(gates * width * (source.width + width));
        operations.additions += (lstm ? 8 : 7) * width;
        operations.multiplications += 3 * width;
        operations.divisions += (gates - 1) * width;
        operations.functions["expf"] += (gates - 1) * width;
        operations.functions["tanhf"] += (lstm ? 2 : 1) * width;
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
        return "(double)observation[" + Count(activity.feature) + "] " + (activity.above ? ">" : "<=") + " "
            + PolicyDoubleLiteral(activity.threshold, "an activity threshold");
    }

    static std::string LowerBound(schema::ActionGroup const& group)
    {
        return detail::PolicyFloatLiteral(detail::ClipBound(group.lowerBound), "a bound of action '" + group.name + "'");
    }

    static std::string UpperBound(schema::ActionGroup const& group)
    {
        return detail::PolicyFloatLiteral(detail::ClipBound(group.upperBound), "a bound of action '" + group.name + "'");
    }

    /** @brief The action of an inactive component, as in training: 0 or the bound nearest to it, the middle with a tanh. */
    std::string InactiveLiteral(std::size_t axis) const
    {
        if (schema::ActionGroup const* const mapped = detail::TanhGroup(*model_.task, axis))
        {
            return detail::PolicyFloatLiteral(schema::TanhCommand(0.F, static_cast<float>(mapped->lowerBound),
                static_cast<float>(mapped->upperBound)), "an inactive action");
        }
        return NeutralLiteral(axis);
    }

    /**
     * @brief The action of a refused decision: 0, or the bound nearest to it.
     * @details Never the middle of a tanh: a pump would run at half power because a sensor failed.
     */
    std::string NeutralLiteral(std::size_t axis) const
    {
        schema::ActionGroup const* group = detail::TanhGroup(*model_.task, axis);
        if (group == nullptr) group = detail::ClippedGroup(*model_.task, axis);
        return group == nullptr ? "0.0f"
                                : detail::PolicyFloatLiteral(std::clamp(0.F, detail::ClipBound(group->lowerBound),
                                                   detail::ClipBound(group->upperBound)), "a neutral action");
    }

    /** @brief Whether every component that can be inactive then has the action of a refused decision: all but those of a tanh. */
    bool InactiveIsNeutral() const
    {
        return std::all_of(activities_.begin(), activities_.end(),
            [&](auto const& entry) { return InactiveLiteral(entry.first) == NeutralLiteral(entry.first); });
    }

    /** @brief The lines of `statement`, for the component `axis` under its activity rule. */
    void WhenActive(std::size_t axis, std::vector<std::string> const& lines)
    {
        std::string const condition = ActiveCondition(axis);
        std::string const indent = std::string(Indent) + "    ";
        if (!condition.empty())
        {
            body_ << indent << "if (" << condition << ") {\n";
        }
        for (std::string const& line : lines)
        {
            body_ << indent << (condition.empty() ? "" : "    ") << line << "\n";
        }
        if (!condition.empty())
        {
            body_ << indent << "}\n";
        }
    }

    /** @brief What the training library checks too: a network output that is not finite is refused. */
    void RequireFiniteHead(BlockType type)
    {
        std::optional<Output> const head = HeadOf(type);
        if (head)
        {
            body_ << Indent << "if (!" << Name("finite") << "(" << head->Pointer() << ", " << Count(head->width)
                  << ")) {\n" << Indent << "    finite = false;\n" << Indent << "}\n";
        }
    }

    /** @brief The deterministic action from the head outputs: heads::ActionDistribution::Mode, then the bounds. */
    void EmitAction()
    {
        heads::ActionHeads const& heads = model_.heads;
        for (BlockType const type : {BlockType::GaussianHead, BlockType::BernoulliHead, BlockType::CategoricalHead})
        {
            RequireFiniteHead(type);
        }
        bool const embeds = usesEmbedding_; // Only an embedding can have refused before.
        body_ << Indent << (embeds ? "if ((status == " + upper_ + "_OK) && (!finite)) {\n" : "if (!finite) {\n")
              << Indent << "    status = " << upper_ << "_BAD_OUTPUT;\n" << Indent << "}\n"
              << Indent << "if (status == " << upper_ << "_OK) {\n"
              << Indent << "    /* The deterministic action: means, decisions and most likely allowed categories. */\n";
        if (!heads.gaussianAxes.empty())
        {
            EmitGaussianActions(RequireHead(BlockType::GaussianHead, heads.gaussianAxes.size()));
        }
        if (!heads.bernoulliAxes.empty())
        {
            Output const logits = RequireHead(BlockType::BernoulliHead, heads.bernoulliAxes.size());
            for (std::size_t component = 0; component < heads.bernoulliAxes.size(); ++component)
            {
                std::size_t const axis = heads.bernoulliAxes[component];
                bool const oneOnTie = std::find(heads.oneOnTie.begin(), heads.oneOnTie.end(), axis) != heads.oneOnTie.end();
                WhenActive(axis, {ActionOf(axis) + " = (" + logits.Element(component)
                    + (oneOnTie ? " >= 0.0f" : " > 0.0f") + ") ? 1.0f : 0.0f;"});
            }
        }
        EmitCategoricalActions();
        body_ << Indent << "}\n";
    }

    static std::string ActionOf(std::size_t axis) { return "chosen[" + Count(axis) + "]"; }

    void EmitGaussianActions(Output const& means)
    {
        for (std::size_t component = 0; component < model_.heads.gaussianAxes.size(); ++component)
        {
            std::size_t const axis = model_.heads.gaussianAxes[component];
            std::string value = means.Element(component);
            if (schema::ActionGroup const* const group = detail::ClippedGroup(*model_.task, axis))
            {
                usesClip_ = true;
                value = Name("clip") + "(" + value + ", " + LowerBound(*group) + ", " + UpperBound(*group) + ")";
            }
            else if (schema::ActionGroup const* const mapped = detail::TanhGroup(*model_.task, axis))
            {
                usesClip_ = true;
                usesSquash_ = true;
                ++squashed_;
                value = Name("squash") + "(" + value + ", " + LowerBound(*mapped) + ", " + UpperBound(*mapped) + ")";
            }
            WhenActive(axis, {ActionOf(axis) + " = " + value + ";"});
        }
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
            std::string const categories = Count(component.categories);
            std::string const mask = component.maskOffset
                ? Output{"observation", *component.maskOffset, component.categories, 1, {}}.Pointer() : std::string("NULL");
            std::string const choose = Name("mode") + "(" + logits.Pointer(offset) + ", " + mask + ", " + categories + ")";
            std::string const choice = "choice" + std::to_string(component.axis);
            if (!component.maskOffset)
            {
                WhenActive(component.axis, {"const size_t " + choice + " = " + choose + ";",
                    ActionOf(component.axis) + " = (float)" + choice + ";"});
            }
            else
            {
                WhenActive(component.axis, {"const size_t " + choice + " = " + choose + ";",
                    "if (" + choice + " < " + categories + ") {",
                    "    " + ActionOf(component.axis) + " = (float)" + choice + ";",
                    "} else {",
                    "    status = " + upper_ + "_BAD_INPUT; /* no category is allowed */",
                    "}"});
            }
            offset += component.categories;
        }
    }

    // --- Costs -------------------------------------------------------------------------------

    PolicyExportOperations& Operations() { return cost_.blocks.back().operations; }

    /** @brief Products added one after the other: a sum of `count` terms. */
    void CountProducts(std::size_t count)
    {
        Operations().multiplications += count;
        Operations().additions += count;
    }

    /** @brief `rows` dense layers and their activations, each counted at its most expensive branch. */
    void CountDense(std::size_t inputs, std::size_t outputs, graph::Activation activation, std::size_t rows = 1)
    {
        std::size_t const values = outputs * rows;
        CountProducts(inputs * values);
        PolicyExportOperations& operations = Operations();
        switch (activation)
        {
        case graph::Activation::Tanh:
            operations.functions["tanhf"] += values;
            break;
        case graph::Activation::Elu:
            operations.functions["expm1f"] += values;
            break;
        case graph::Activation::LeakyRelu:
            operations.multiplications += values;
            break;
        case graph::Activation::Gelu:
            operations.multiplications += 3 * values;
            operations.additions += values;
            operations.functions["erff"] += values;
            break;
        case graph::Activation::Sigmoid:
            operations.additions += values;
            operations.divisions += values;
            operations.functions["expf"] += values;
            break;
        case graph::Activation::Relu:
        case graph::Activation::Identity:
            break;
        }
    }

    void CountSoftmax(std::size_t capacity, std::size_t rows)
    {
        Operations().additions += 2 * capacity * rows;
        Operations().divisions += capacity * rows;
        Operations().functions["expf"] += capacity * rows;
    }

    /** @brief What surrounds the blocks: the normalization, the neutral and the chosen action, the working copy of the memory. */
    void CountSurroundings()
    {
        cost_.stateBytes = std::max<std::size_t>(memorySize_, 1) * FloatBytes;
        cost_.stateBytes += inputs_.ReadsCommand() ? model_.task->actionSize * FloatBytes + IndexBytes : 0;
        cost_.stateBytes += (inputs_.observationKept + inputs_.actionsKept) * DoubleBytes;
        cost_.stackBytes += (memorySize_ + model_.task->actionSize) * FloatBytes;
        cost_.constantBytes += computedAt_.size() * IndexBytes;
        cost_.constantBytes += model_.task->actionSize * FloatBytes;
        if (squashed_ != 0)
        {
            cost_.blocks.push_back({"'commands' (tanh)", 0, {}});
            Operations().functions["tanhf"] += squashed_;
            Operations().additions += 3 * squashed_;
            Operations().multiplications += 2 * squashed_;
        }
        if (!Normalized())
        {
            return;
        }
        std::size_t const size = model_.task->observation.size;
        cost_.stackBytes += size * FloatBytes;
        cost_.constantBytes += size * (3 * DoubleBytes + IndexBytes + FlagBytes);
        for (std::size_t value = 0; value < size; ++value)
        {
            // (value - center) / scale
            cost_.doubleOperations += TransformOf(value) == core::ObservationNormalizationSpec::Raw ? 0 : 2;
        }
    }

    bool Normalized() const noexcept { return model_.normalizer != nullptr && model_.normalizer->Enabled(); }

    // --- compute.json ------------------------------------------------------------------------

    void WriteComputations(PolicyExportComputation const& computation)
    {
        inputs_ = detail::PlaceInputs(computation);
        if (!computation.observation.outputs.empty())
        {
            observation_ = detail::WriteComputation(computation.observation, inputs_.observation, "observed", lower_);
            computedAt_ = detail::ComputedPlaces(computation.observation, *model_.task);
        }
        if (!computation.actions.outputs.empty())
        {
            commands_ = detail::WriteComputation(computation.actions, inputs_.actions, "sent", lower_);
            for (std::size_t const axis : computation.commands)
            {
                usesClip_ = usesClip_ || BoundsOf(axis) != nullptr;
            }
        }
        cost_.observation = observation_.operations;
        cost_.commands = commands_.operations;
    }

    bool Observes() const noexcept { return observation_.outputs != 0; }
    bool Commands() const noexcept { return commands_.outputs != 0; }
    bool Computes() const noexcept { return Observes() || Commands(); }

    /** @brief The bounds the game would keep the component `axis` within, or null. */
    schema::ActionGroup const* BoundsOf(std::size_t axis) const
    {
        schema::ActionGroup const* const clipped = detail::ClippedGroup(*model_.task, axis);
        return clipped != nullptr ? clipped : detail::TanhGroup(*model_.task, axis);
    }

    static std::string KeptArray(std::string const& name, std::size_t size)
    {
        return size == 0 ? std::string() : "    double " + name + "[" + std::to_string(size) + "];\n";
    }

    std::string ObserveSignature() const
    {
        return "int " + lower_ + "_observe(" + (!inputs_.ObservationTakesState() ? "" : (inputs_.observationKept == 0 ? "const " : "") + lower_ + "_state* state, ")
            + "const double* signals, float* observation)";
    }

    std::string CommandSignature() const
    {
        return "int " + lower_ + "_command(" + lower_ + "_state* state, const double* signals, const float* action, float* command)";
    }

    std::string ObserveDeclaration() const
    {
        return Observes() ? "/* The observation of a decision, computed from " + upper_ + "_SIGNAL_SIZE values of the game. Returns\n   " + upper_
                + "_BAD_INPUT, and writes nothing, when a computed value is not a finite number"
                + (observation_.checks.empty() ? "" : ",\n   or when a flag, a category or a presence is not one of its whole numbers") + ". */\n"
                + (inputs_.observationKept == 0 ? "" : "/* Once per step: its blocks keep values in the state for the next one. */\n") + ObserveSignature() + ";\n\n"
            : "";
    }

    std::string CommandDeclaration() const
    {
        return Commands() ? "/* What to send to the game: the action of " + lower_ + "_act, as compute.json changes it. `command` may be the\n"
                "   same array. Returns " + upper_ + "_BAD_INPUT for an action or a computed value that is not a finite number"
                + (commands_.checks.empty() ? "" : ",\n   or a flag, a category or a presence that is not one of its whole numbers")
                + ": the command is then\n   neutral, and the state unchanged. */\n" + CommandSignature() + ";\n\n"
            : "";
    }

    /** @brief The computation, then its values at their places: compute::Runner::Run. */
    void WriteObserve(std::ostream& out) const
    {
        std::size_t const size = computedAt_.size();
        out << "/* Where each computed value goes in the observation. */\n"
            << "static const size_t " << Name("computed_at") << "[" << size << "] = {";
        for (std::size_t value = 0; value < size; ++value)
        {
            out << (value % LiteralsPerLine == 0 ? "\n    " : " ") << Count(computedAt_[value]) << (value + 1 == size ? "" : ",");
        }
        out << "\n};\n\n" << ObserveSignature() << "\n{\n    int status = " << upper_ << "_BAD_INPUT;\n"
            << (observation_.readsSignals ? "" : "    (void)signals;\n") << observation_.statements << "    if (" << observation_.checks
            << Name("finite") << "(computed, " << Count(size) << ")) {\n"
            << "        for (size_t value = 0U; value < " << Count(size) << "; ++value) {\n"
            << "            observation[" << Name("computed_at") << "[value]] = computed[value];\n        }\n" << observation_.keeps
            << "        status = " << upper_ << "_OK;\n    }\n    return status;\n}\n\n";
    }

    /** @brief What the environment of the training sends to the game: compute/computed_environment.cpp. */
    void WriteCommand(std::ostream& out) const
    {
        std::string const bytes = Count(model_.task->actionSize) + " * sizeof(float)";
        out << CommandSignature() << "\n{\n    int status = " << upper_ << "_BAD_INPUT;\n"
            << (inputs_.ReadsCommand() || inputs_.actionsKept != 0 ? "" : "    (void)state;\n") << (commands_.readsSignals ? "" : "    (void)signals;\n") << commands_.statements
            << "    if (" << commands_.checks << Name("finite") << "(action, " << Count(model_.task->actionSize) << ") && " << Name("finite")
            << "(computed, " << Count(commands_.outputs) << ")) {\n"
            << "        float sent[" << upper_ << "_ACTION_SIZE];\n        (void)memcpy(sent, action, " << bytes << ");\n";
        for (std::size_t value = 0; value < commands_.outputs; ++value)
        {
            std::size_t const axis = model_.computation->commands[value];
            std::string const computed = "computed[" + Count(value) + "]";
            schema::ActionGroup const* const bounds = BoundsOf(axis);
            out << "        sent[" << Count(axis) << "] = "
                << (bounds == nullptr ? computed
                                      : Name("clip") + "(" + computed + ", " + detail::PolicyFloatLiteral(detail::ClipBound(bounds->lowerBound), "a bound")
                               + ", " + detail::PolicyFloatLiteral(detail::ClipBound(bounds->upperBound), "a bound") + ")")
                << ";\n";
        }
        out << commands_.keeps;
        if (inputs_.ReadsCommand())
        {
            out << "        (void)memcpy(state->command, sent, " << bytes << ");\n        state->started = 1;\n";
        }
        out << "        (void)memcpy(command, sent, " << bytes << ");\n        status = " << upper_ << "_OK;\n    } else {\n"
            << "        (void)memcpy(command, " << Name("neutral") << ", " << bytes << ");\n    }\n    return status;\n}\n\n";
    }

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
            << ObserveUse() << " *     " << lower_ << "_act(&state, observation, action);    once per step\n"
            << CommandUse()
            << " * The action is the deterministic one (the mode of the distribution), as ppokit-run play.\n"
            << " * Needs the C99 standard headers only (link with -lm); allocates nothing.\n *\n"
            << " * " << lower_ << "_act returns " << upper_ << "_OK, or refuses what the training refuses and says why: then\n"
            << " * the action is neutral (0, or the nearest bound), the memory is unchanged, and the program\n"
            << " * decides what is safe.\n *\n"
            << " * Numbers: the code repeats the float operations of the training library in the same order.\n"
            << " * Its actions equal those of the library bit for bit when compiled for the same processor\n"
            << " * family with the same C library (expf, tanhf, expm1f, erff of libm), without -ffast-math,\n"
            << " * and without fusing a multiply and an add (FMA): the pragmas below switch that off for GCC,\n"
            << " * Clang and MSVC; with another compiler, or a build that asks for the fusion (-ffp-contract=fast),\n"
            << " * pass -ffp-contract=off or its equivalent. GCC may round a function of a constant better than\n"
            << " * the library does: -fno-builtin removes this last difference.\n *\n";
        WriteSignalNames(out);
        WriteObservationNames(out);
        WriteActionNames(out);
        WriteNormalizationNote(out);
        out << " */\n";
    }

    std::string ObserveUse() const
    {
        return Observes() ? " *     " + lower_ + "_observe(" + (inputs_.ObservationTakesState() ? "&state, " : "")
                + "signals, observation);        once per step, from the values below\n"
            : "";
    }

    std::string CommandUse() const
    {
        return Commands() ? " *     " + lower_ + "_command(&state, signals, action, command);    then send the command, not the action\n" : "";
    }

    /** @brief The values to read in the game, when the header computes something from them. */
    void WriteSignalNames(std::ostream& out) const
    {
        if (!Computes())
        {
            return;
        }
        out << " * Signals: " << inputs_.signalSize << " values, in double.\n" << detail::DescribeSignals(inputs_);
        if (std::any_of(inputs_.signals.begin(), inputs_.signals.end(), [](schema::SignalSpec const& signal) { return signal.kind == schema::SignalKind::Set; }))
        {
            out << " * An entity that is not present is not read: leave any number at its place.\n";
        }
        std::string kept;
        for (compute::OutputGroup const& group : model_.computation->observation.groups)
        {
            kept += group.native ? (kept.empty() ? "" : ", ") + InComment(group.name) : "";
        }
        if (Observes() && !kept.empty())
        {
            out << " * " << lower_ << "_observe writes the computed values of the observation. Write these groups yourself: " << kept << ".\n";
        }
        out << " *\n";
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
        if (group.mapping == schema::ActionMapping::Tanh)
        {
            text << "a continuous value, brought between " << group.lowerBound << " and " << group.upperBound
                 << " by a tanh as in the training";
            return text.str();
        }
        bool const clipped = group.mapping == schema::ActionMapping::Clip;
        text << "a continuous value, " << (clipped ? "clipped to " : "not clipped; its bounds are ") << group.lowerBound
             << " .. " << group.upperBound << (clipped ? " as in the environment" : "");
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
                    out << "; " << InactiveLiteral(axis) << " unless " << ActiveCondition(axis);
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
        out << "#ifdef " << upper_ << "_IMPLEMENTATION\n#include <float.h>\n#include <math.h>\n#include <stdbool.h>\n"
            << "#include <stddef.h>\n#include <string.h>\n#endif\n\n"
            << "#ifndef " << upper_ << "_POLICY_H\n#define " << upper_ << "_POLICY_H\n\n"
            << "#ifdef __cplusplus\nextern \"C\" {\n#endif\n\n"
            << "/* Values of an observation, of an action, and of the memory of the recurrent blocks. */\n"
            << (Computes() ? "#define " + upper_ + "_SIGNAL_SIZE " + std::to_string(inputs_.signalSize) + "\n" : "")
            << "#define " << upper_ << "_OBSERVATION_SIZE " << model_.task->observation.size << "\n"
            << "#define " << upper_ << "_ACTION_SIZE " << model_.task->actionSize << "\n"
            << "#define " << upper_ << "_MEMORY_SIZE " << memorySize_ << "\n\n"
            << "/* The update of the training this policy comes from, and the SHA-256 of its policy file. */\n"
            << "#define " << upper_ << "_POLICY_UPDATE " << model_.update << "\n"
            << "#define " << upper_ << "_POLICY_SHA256 \"" << model_.policySha256 << "\"\n\n"
            << "/* What a decision returns: fine; refused, the observation holds a value that is not a finite number,\n"
               "   a category that does not exist, or a mask that allows nothing; refused, the network overflowed. */\n"
            << "#define " << upper_ << "_OK 0\n"
            << "#define " << upper_ << "_BAD_INPUT 1\n"
            << "#define " << upper_ << "_BAD_OUTPUT 2\n\n"
            << "/* What the policy remembers from one step to the next (nothing for a policy without memory)"
            << (inputs_.ReadsCommand() ? ",\n   then the last command sent and whether there was one in this episode" : "")
            << (inputs_.observationKept + inputs_.actionsKept != 0 ? ",\n   then what the blocks of compute.json keep" : "") << ". */\n"
            << "typedef struct " << lower_ << "_state {\n    float memory[" << std::max<std::size_t>(memorySize_, 1) << "];\n"
            << (inputs_.ReadsCommand() ? "    float command[" + std::to_string(model_.task->actionSize) + "];\n    int started;\n" : "")
            << KeptArray("observed", inputs_.observationKept) << KeptArray("sent", inputs_.actionsKept) << "} " << lower_ << "_state;\n\n"
            << "/* Forgets the episode: call it before the first step of every episode. */\n"
            << "void " << lower_ << "_reset(" << lower_ << "_state* state);\n\n"
            << ObserveDeclaration() << "/* One decision: reads " << upper_ << "_OBSERVATION_SIZE values, writes " << upper_
            << "_ACTION_SIZE values, returns\n   " << upper_ << "_OK or why it refused. */\n"
            << "int " << lower_ << "_act(" << lower_ << "_state* state, const float* observation, float* action);\n\n"
            << CommandDeclaration()
            << "/* In the test file written beside this header, for a program that compiles it too: the number of\n"
               "   checks that failed, and the largest difference on a continuous action. */\n"
            << "int " << lower_ << "_self_test(float* largest_difference);\n\n"
            << "#ifdef __cplusplus\n}\n#endif\n\n#endif /* " << upper_ << "_POLICY_H */\n\n";
    }

    std::string Helpers() const
    {
        std::string helpers = FiniteHelper;
        if (usesDense_)
        {
            helpers += Replaced(ActivateHelper, "@leaky", detail::PolicyFloatLiteral(graph::LeakyReluSlope, "the leaky relu slope"));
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
        helpers += usesClip_ ? ClipHelper : "";
        helpers += usesSquash_ ? SquashHelper : "";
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
        return TransformOf(value) == core::ObservationNormalizationSpec::Raw ? "false" : "true";
    }

    std::string CenterLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return PolicyDoubleLiteral(feature == core::ObservationNormalizationSpec::Raw ? 0.0 : model_.normalizer->Center(feature),
            "a normalization center");
    }

    std::string ScaleLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return PolicyDoubleLiteral(feature == core::ObservationNormalizationSpec::Raw ? 1.0 : model_.normalizer->Scale(feature),
            "a normalization scale");
    }

    std::string ClipLiteral(std::size_t value) const
    {
        std::size_t const feature = TransformOf(value);
        return PolicyDoubleLiteral(
            feature == core::ObservationNormalizationSpec::Raw ? 0.0 : model_.normalizer->Spec().features[feature].clip,
            "a normalization clip");
    }

    /** @brief Index of the presence flag of the entity of `value`, or the observation size outside a masked set. */
    std::string PresenceLiteral(std::size_t value) const
    {
        std::size_t const presence = model_.normalizer->Spec().presenceOf[value];
        return presence == core::ObservationNormalizationSpec::Raw ? Count(model_.task->observation.size) : Count(presence);
    }

    /** @brief The tables and the function of core::ObservationNormalizer::Normalize, statistics included. */
    void WriteNormalization(std::ostream& out) const
    {
        std::string const size = upper_ + "_OBSERVATION_SIZE";
        out << "/* Observation normalization of the model: true where a value is transformed, then its center,\n"
               "   scale and clip, and the index of the presence flag of its entity (" << size << ":\n"
               "   always present). */\n";
        WriteValueTable(out, "bool", Name("normalized"), MemberLiteral(&HeaderWriter::NormalizedFlag));
        WriteValueTable(out, "double", Name("center"), MemberLiteral(&HeaderWriter::CenterLiteral));
        WriteValueTable(out, "double", Name("scale"), MemberLiteral(&HeaderWriter::ScaleLiteral));
        WriteValueTable(out, "double", Name("clip_at"), MemberLiteral(&HeaderWriter::ClipLiteral));
        WriteValueTable(out, "size_t", Name("present_at"), MemberLiteral(&HeaderWriter::PresenceLiteral));
        out << Replaced(Replaced(Expand(NormalizeHelper), "@size", size), "@flag", FlagThreshold);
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
            << "_IMPLEMENTATION_DONE\n\n"
            << ContractionOff << tables_.str() << "\n" << Helpers();
        if (Normalized())
        {
            WriteNormalization(out);
        }
        out << (InactiveIsNeutral() ? "/* The action of a refused decision, and of a component that is not active. */\n"
                                    : "/* The action of a refused decision: 0, or the bound nearest to it. */\n")
            << "static const float " << Name("neutral") << "[" << model_.task->actionSize << "] = {";
        for (std::size_t axis = 0; axis < model_.task->actionSize; ++axis)
        {
            out << (axis == 0 ? "" : ", ") << NeutralLiteral(axis);
        }
        out << "};\n\n"
            << "void " << lower_ << "_reset(" << lower_ << "_state* state)\n{\n"
            << "    (void)memset(state->memory, 0, sizeof(state->memory));\n"
            << (inputs_.observationKept == 0 ? "" : "    (void)memset(state->observed, 0, sizeof(state->observed));\n")
            << (inputs_.actionsKept == 0 ? "" : "    (void)memset(state->sent, 0, sizeof(state->sent));\n")
            << (inputs_.ReadsCommand() ? "    (void)memcpy(state->command, " + Name("neutral") + ", sizeof(state->command));\n    state->started = 0;\n" : "")
            << "}\n\n" << detail::ComputationHelpers(observation_, commands_, lower_);
        if (Observes())
        {
            WriteObserve(out);
        }
        if (Commands())
        {
            WriteCommand(out);
        }
        WriteAct(out);
        out << ContractionRestore << "\n#endif /* " << upper_ << "_IMPLEMENTATION_DONE */\n#endif /* "
            << upper_ << "_IMPLEMENTATION */\n";
    }

    /** @brief The function that decides: it refuses, or computes everything before it changes the memory. */
    void WriteAct(std::ostream& out) const
    {
        std::string const actionBytes = Count(model_.task->actionSize) + " * sizeof(float)";
        std::string const memoryBytes = Count(memorySize_) + " * sizeof(float)";
        // Without computed commands, the game receives this action.
        bool const records = inputs_.ReadsCommand() && !Commands();
        out << "int " << lower_ << "_act(" << lower_ << "_state* state, const float* observation, float* action)\n{\n"
            << "    int status = " << upper_ << "_OK;\n" << (memorySize_ == 0 && !records ? "    (void)state;\n" : "")
            << "    if (!" << Name("finite") << "(observation, " << Count(model_.task->observation.size) << ")) {\n"
            << "        status = " << upper_ << "_BAD_INPUT;\n    } else {\n" << Indent << "bool finite = true;\n"
            << Indent << "float chosen[" << upper_ << "_ACTION_SIZE];\n";
        if (Normalized())
        {
            out << Indent << "float input[" << upper_ << "_OBSERVATION_SIZE];\n";
        }
        if (memorySize_ != 0)
        {
            out << Indent << "float memory[" << upper_ << "_MEMORY_SIZE];\n";
        }
        out << locals_.str() << Indent << "(void)memcpy(chosen, " << Name("neutral") << ", " << actionBytes << ");\n";
        for (auto const& [axis, activity] : activities_)
        {
            if (InactiveLiteral(axis) != NeutralLiteral(axis))
            {
                out << Indent << "chosen[" << Count(axis) << "] = " << InactiveLiteral(axis) << ";\n";
            }
        }
        if (memorySize_ != 0)
        {
            out << Indent << "(void)memcpy(memory, state->memory, " << memoryBytes << ");\n";
        }
        if (Normalized())
        {
            out << Indent << Name("normalize") << "(observation, input);\n";
        }
        // Written last: a caller may give one array for the observation and the action.
        out << body_.str() << Indent << "if (status == " << upper_ << "_OK) {\n" << Indent
            << "    (void)memcpy(action, chosen, " << actionBytes << ");\n";
        if (memorySize_ != 0)
        {
            out << Indent << "    (void)memcpy(state->memory, memory, " << memoryBytes << ");\n";
        }
        if (records)
        {
            out << Indent << "    (void)memcpy(state->command, chosen, " << actionBytes << ");\n" << Indent << "    state->started = 1;\n";
        }
        out << Indent << "}\n";
        out << "    }\n    if (status != " << upper_ << "_OK) {\n"
            << "        (void)memcpy(action, " << Name("neutral") << ", " << actionBytes << ");\n";
        out << "    }\n    return status;\n}\n";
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
    PolicyExportCost cost_;
    /** @brief What compute.json computes; without outputs, nothing. */
    detail::ExportedInputs inputs_;
    detail::ComputationSource observation_;
    detail::ComputationSource commands_;
    std::vector<std::size_t> computedAt_;
    bool usesDense_ = false;
    bool usesLayerNorm_ = false;
    bool usesEmbedding_ = false;
    bool usesGru_ = false;
    bool usesLstm_ = false;
    bool usesMode_ = false;
    bool usesClip_ = false;
    bool usesSquash_ = false;
    /** @brief Components of the action that go through a tanh. */
    std::size_t squashed_ = 0;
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
    // Every group left "native" and no command: there is nothing to compute.
    PolicyExportComputation const* const computation = setup.computation;
    bool const computes = computation != nullptr && !(computation->observation.outputs.empty() && computation->actions.outputs.empty());
    model.computation = computes ? computation : nullptr;
    return model;
}

/** @brief Steps of the rollout of the team learner the policy is loaded into: it never samples. */
constexpr std::size_t ExportTeamSteps = 1;

/** @brief The header of a loaded actor and its two companions; `decide` runs the training library. */
PolicyExportFiles FilesOf(PolicyExportModel const& model, std::string const& headerName, detail::Decide const& decide)
{
    HeaderWriter writer(model);
    PolicyExportFiles files;
    files.header = writer.Write();
    files.cost = writer.Cost();
    detail::PolicyTestSequence const sequence = detail::DrawTestSequence(model, decide);
    detail::ComputationTests computed;
    if (model.computation != nullptr && !model.computation->observation.outputs.empty())
    {
        computed.observation = detail::DrawObservationSequence(*model.computation, *model.task);
    }
    if (model.computation != nullptr && !model.computation->actions.outputs.empty())
    {
        computed.commands = detail::DrawCommandSequence(*model.computation, *model.task);
    }
    files.testDecisions = sequence.steps;
    files.test = detail::PolicyTestSource(model, headerName, sequence, computed);
    files.report = detail::PolicyReport(model, headerName, files.cost, sequence, computed);
    return files;
}

PolicyExportFiles ExportTeam(PolicyExportSetup const& setup, std::string const& headerName)
{
    graph::TeamGraphLearner learner(*setup.task, *setup.graphs, core::InferenceSettings(setup.settings),
        ExportTeamSteps, 1, setup.sequenceLength);
    learner.LoadPolicy(setup.policyFile, schema::ArtifactIdentityOf(*setup.task, *setup.graphs));
    PolicyExportModel model = ModelOf(setup);
    model.graph = &learner.Models().Actor();
    model.inputs = schema::MakeInputSlices(setup.graphs->actor, "actor", *setup.task);
    model.heads = learner.Models().Heads();
    model.normalizer = &learner.ObservationStatistics();
    // The first agent of the team decides, alone.
    std::size_t const agents = setup.task->maximumAgents;
    std::vector<float> observations(agents * setup.task->observation.size);
    std::vector<float> actions(agents * setup.task->actionSize);
    std::vector<std::uint8_t> available(agents, 0);
    available[0] = 1;
    return FilesOf(model, headerName, [&](float const* observation, float* action, bool newEpisode) {
        if (newEpisode)
        {
            learner.StartEpisodes();
        }
        std::copy_n(observation, setup.task->observation.size, observations.begin());
        learner.Act(observations.data(), available.data(), actions.data(), true);
        // The deterministic play of a team does not look for them; its training and the header do.
        graph::Graph& actor = learner.Models().Actor();
        for (std::size_t output = 0; output < actor.OutputCount(); ++output)
        {
            float const* const values = actor.Output(output).values;
            if (!std::all_of(values, values + actor.OutputShape(output).width, [](float value) { return std::isfinite(value); }))
            {
                throw std::runtime_error("export: non-finite actor output");
            }
        }
        std::copy_n(actions.begin(), setup.task->actionSize, action);
    });
}

PolicyExportFiles ExportSingle(PolicyExportSetup const& setup, std::string const& headerName)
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
    return FilesOf(model, headerName, [&learner](float const* observation, float* action, bool newEpisode) {
        if (newEpisode)
        {
            learner.StartEpisodes();
        }
        learner.Mean(observation, action);
    });
}

} // namespace

/** @brief `text` with a decimal point when it reads as an integer, so that it is a floating literal. */
std::string detail::AsFloating(std::string text)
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
std::string detail::PolicyFloatLiteral(float value, std::string const& what)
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
    return detail::AsFloating(text) + "f";
}

std::string detail::PolicyDoubleLiteral(double value, std::string const& what)
{
    if (!std::isfinite(value))
    {
        throw PolicyExportError("export: " + what + " is not a finite number");
    }
    char text[64];
    std::snprintf(text, sizeof(text), "%.*g", DoubleDigits, value);
    return AsFloating(text);
}

std::string detail::Replaced(std::string text, std::string const& mark, std::string const& by)
{
    for (std::size_t at = text.find(mark); at != std::string::npos; at = text.find(mark, at + by.size()))
    {
        text.replace(at, mark.size(), by);
    }
    return text;
}

std::string detail::UpperCase(std::string text)
{
    std::transform(text.begin(), text.end(), text.begin(), [](char letter) {
        return letter >= 'a' && letter <= 'z' ? static_cast<char>(letter - 'a' + 'A') : letter;
    });
    return text;
}

/** @brief `text` safe inside a C comment: a name of task.json cannot close it. */
std::string detail::InComment(std::string text)
{
    text = detail::Replaced(std::move(text), "*/", "* /");
    std::replace(text.begin(), text.end(), '\n', ' ');
    std::replace(text.begin(), text.end(), '\r', ' ');
    return text;
}

float detail::ClipBound(double bound) noexcept
{
    return static_cast<float>(std::clamp(bound, -static_cast<double>(FLT_MAX), static_cast<double>(FLT_MAX)));
}

schema::ActionGroup const* detail::ClippedGroup(schema::TaskSchema const& task, std::size_t axis) noexcept
{
    for (schema::ActionGroup const& group : task.actions)
    {
        if (axis >= group.offset && axis < group.offset + group.Size())
        {
            bool const clipped =
                group.head == schema::ActionHead::Gaussian && group.mapping == schema::ActionMapping::Clip;
            return clipped ? &group : nullptr;
        }
    }
    return nullptr;
}

schema::ActionGroup const* detail::TanhGroup(schema::TaskSchema const& task, std::size_t axis) noexcept
{
    for (schema::ActionGroup const& group : task.actions)
    {
        if (axis >= group.offset && axis < group.offset + group.Size())
        {
            return group.head == schema::ActionHead::Gaussian && group.mapping == schema::ActionMapping::Tanh ? &group : nullptr;
        }
    }
    return nullptr;
}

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

PolicyExportComputation ExportedComputation(schema::ComputeSchema const& compute)
{
    PolicyExportComputation computation;
    computation.observation = compute::Expand(compute);
    computation.observationInputs = compute.inputs;
    computation.actions = compute::ExpandActions(compute.actions);
    computation.actionInputs = compute.actions.inputs;
    for (schema::ComputeCommand const& command : compute.actions.commands)
    {
        computation.commands.push_back(command.component);
    }
    return computation;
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

void RequireExportableObservation(PolicyExportComputation const* computation)
{
    if (computation && !computation->observation.policies.empty())
        throw PolicyExportError("export: C export does not support a frozen policy block in compute.json");
}

std::string GeneratePolicyHeader(PolicyExportModel const& model)
{
    if (model.task == nullptr || model.actor == nullptr || model.graph == nullptr)
    {
        throw std::invalid_argument("policy export: a task, an actor and its graph are required");
    }
    RequireExportableObservation(model.computation);
    RequirePrefix(model.prefix);
    RequireExportable(*model.actor);
    return HeaderWriter(model).Write();
}

PolicyExportFiles ExportPolicy(PolicyExportSetup const& setup, std::string const& headerName)
{
    if (setup.task == nullptr || setup.graphs == nullptr)
    {
        throw std::invalid_argument("policy export: a task and its networks are required");
    }
    RequireExportableObservation(setup.computation);
    RequirePrefix(setup.prefix);
    RequireExportable(setup.graphs->actor);
    return setup.task->maximumAgents > 1 ? ExportTeam(setup, headerName) : ExportSingle(setup, headerName);
}

std::string ExportPolicyHeader(PolicyExportSetup const& setup)
{
    return ExportPolicy(setup, "policy.h").header;
}

} // namespace ppokit::tools
