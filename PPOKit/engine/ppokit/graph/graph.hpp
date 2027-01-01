// SPDX-FileCopyrightText: 2026 benoitfragit
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
/**
 * @file
 * @brief Graph engine of PPOKit: nodes wired port to port, forward and backward passes.
 * @details A Graph is a list of nodes in topological order. Every node reads the outputs of
 * earlier nodes (its sources) and owns its own output buffer, so a forward pass is a single
 * sweep and a backward pass the reverse sweep. Gradients reaching a node from several
 * consumers are summed. Every buffer is allocated while the graph is built: Forward and
 * Backward never allocate.
 *
 * Signals are either vectors `[width]` or sets `[capacity x width]` with a presence mask.
 * The mask of a set follows the values: an entity encoder keeps the mask of its input set.
 *
 * Batches: a pass runs `rows` rows at once (one by default), up to the rows given to
 * Reserve. A signal then holds its rows one after the other, and so do the gradients. A
 * batch computes what its rows compute one by one, in the same order, bit for bit: outputs,
 * gradients and accumulated parameter gradients (see ppokit/graph/blocks.hpp).
 *
 * Inputs bound with Forward must stay valid until Backward returns, as for the blocks.
 * User guide: reference/blocks.md on the website.
 */
#pragma once

#include "ppokit/graph/blocks.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace ppokit::graph {

/** @brief Kind of signal carried by a port. */
enum class SignalKind : std::uint8_t
{
    Vector,
    Set,
};

/** @brief Shape of a signal: `width` values, or `capacity` entities of `width` values. */
struct Shape final
{
    SignalKind kind = SignalKind::Vector;
    std::size_t capacity = 1;
    std::size_t width = 0;

    static Shape Vector(std::size_t width) { return {SignalKind::Vector, 1, width}; }
    static Shape Set(std::size_t capacity, std::size_t width) { return {SignalKind::Set, capacity, width}; }

    std::size_t Size() const
    {
        if (width && capacity > std::numeric_limits<std::size_t>::max() / width)
            throw std::length_error("PPOKit graph: signal size overflow");
        return capacity * width;
    }
    bool operator==(Shape const& other) const noexcept
    {
        return kind == other.kind && capacity == other.capacity && width == other.width;
    }
    bool operator!=(Shape const& other) const noexcept { return !(*this == other); }
};

/** @brief Readable form of a shape, for error messages: `vector[8]` or `set[10 x 13]`. */
std::string Describe(Shape const& shape);

/** @brief Non-owning view of the rows of a signal, one after the other; `mask` is null for vectors. */
struct Signal final
{
    float const* values = nullptr;
    std::uint8_t const* mask = nullptr;
};

/**
 * @brief One block of a graph.
 * @details A node declares its input ports and their shapes when it is constructed, then
 * computes its output from the signals of its sources. Backward ADDS the gradient of each
 * input to the given buffers (several nodes may feed from the same source). Both take the
 * rows of the pass, at most the rows given to Reserve (a node is built for one).
 */
class Node
{
public:
    Node() = default;
    Node(Node const&) = delete;
    Node& operator=(Node const&) = delete;
    virtual ~Node() = default;

    /** @brief Block type, as written in `graph.json` (`dense`, `masked_attention`...). */
    virtual char const* Type() const noexcept = 0;
    /** @brief Names of the input ports, in the order of Forward's `inputs`. */
    virtual std::vector<std::string> InputPorts() const = 0;
    /** @brief Shape expected on each input port. */
    virtual std::vector<Shape> InputShapes() const = 0;
    virtual Shape OutputShape() const = 0;

    /** @brief Storage for passes of up to `rows` rows. */
    virtual void Reserve(std::size_t rows) = 0;
    /** @brief Values kept for each row of a pass that nothing else tells: those that a library of the user asks for. */
    virtual std::size_t CacheSize() const noexcept { return 0; }
    /** @brief Floats per row in convolution buffers, zero for all other blocks. */
    virtual std::uint64_t ConvolutionSize() const noexcept { return 0; }
    /** @brief Release storage for backward passes when the graph will only run forward. */
    virtual void PrepareForInference() noexcept {}
    /** @brief Output of `rows` rows of every input. */
    virtual Signal Forward(Signal const* inputs, std::size_t rows) = 0;
    /** @brief Backward of the last Forward, which ran the same `rows`. */
    virtual void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) = 0;

    /**
     * @brief Values of the state a recurrent node carries from a step to the next (its
     *        memory); 0 for the other nodes, which compute a row from that row alone.
     */
    virtual std::size_t StateSize() const noexcept { return 0; }
    /**
     * @brief Recurrent nodes: the states the rows of the following passes start from (see
     *        Graph::BindStates); `offset` is the place of this node's state in them.
     */
    virtual void BindStates(float const* const* /*states*/, std::size_t /*offset*/) noexcept {}
    /**
     * @brief Recurrent nodes whose state is not their output (an lstm, whose state is its
     *        output and its cell): the StateSize() values of the state after row `row` of the
     *        last Forward. Null, the default: the state is the output of the row (a gru).
     */
    virtual float const* NextState(std::size_t /*row*/) const noexcept { return nullptr; }

    /**
     * @brief Nobody reads the gradient of input `port`: Backward may leave its buffer alone.
     * @details For a node that spends time on it; the default computes it all the same.
     */
    virtual void SkipInputGradient(std::size_t /*port*/) noexcept {}

    /**
     * @brief The gradients the next Backward calls must compute (Graph::BackwardToParameters, BackwardToInputs).
     * @details For a node that spends time on the others; the default computes them all the same.
     */
    virtual void SelectGradients(Gradients /*gradients*/) noexcept {}

    /** @brief Random initial parameters; nodes without parameters do nothing. */
    virtual void Initialize(std::mt19937& /*rng*/) {}
    /** @brief Appends the parameter tensors of this node, in a stable order. */
    virtual void CollectParameters(std::vector<Parameter*>& /*parameters*/) {}
};

namespace detail {

/** @brief Adds the first `count` values of `gradient` to `target`. */
inline void Accumulate(float* target, std::vector<float> const& gradient, std::size_t count) noexcept
{
    for (std::size_t index = 0; index < count; ++index)
    {
        target[index] += gradient[index];
    }
}

} // namespace detail

/** @brief Graph input: a group of observation or critic fields, bound at each Forward. */
class InputNode final : public Node
{
public:
    explicit InputNode(Shape shape);

    char const* Type() const noexcept override { return "input"; }
    std::vector<std::string> InputPorts() const override { return {}; }
    std::vector<Shape> InputShapes() const override { return {}; }
    Shape OutputShape() const override { return shape_; }

    /** @brief The rows of the next Forward, owned by the caller. */
    void Bind(Signal signal) noexcept { bound_ = signal; }
    void Reserve(std::size_t /*rows*/) override {}
    Signal Forward(Signal const* /*inputs*/, std::size_t /*rows*/) override { return bound_; }
    void Backward(float const* /*outputGradient*/, float* const* /*inputGradients*/, std::size_t /*rows*/) override {}

private:
    Shape shape_;
    Signal bound_;
};

/** @brief Dense layer on a vector. */
class DenseNode final : public Node
{
public:
    DenseNode(std::size_t inputs, std::size_t width, Activation activation) : dense_(inputs, width, activation) {}

    char const* Type() const noexcept override { return "dense"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(dense_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(dense_.Outputs()); }

    void Reserve(std::size_t rows) override { dense_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { dense_.SkipInputGradient(); }
    void SelectGradients(Gradients gradients) noexcept override { dense_.SelectGradients(gradients); }
    void Initialize(std::mt19937& rng) override { dense_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override;

    Dense& Layer() noexcept { return dense_; }

private:
    Dense dense_;
};

/** @brief Stack of dense layers of the same width and activation. */
class MlpNode final : public Node
{
public:
    MlpNode(std::size_t inputs, std::size_t layers, std::size_t width, Activation activation);

    char const* Type() const noexcept override { return "mlp"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(layers_.front().Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(layers_.back().Outputs()); }

    void Reserve(std::size_t rows) override;
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { layers_.front().SkipInputGradient(); }
    void SelectGradients(Gradients gradients) noexcept override;
    void Initialize(std::mt19937& rng) override;
    void CollectParameters(std::vector<Parameter*>& parameters) override;

    std::vector<Dense>& Layers() noexcept { return layers_; }

private:
    std::vector<Dense> layers_;
};

/** @brief Concatenation of vectors, in port order `in1`, `in2`... */
class ConcatNode final : public Node
{
public:
    explicit ConcatNode(std::vector<std::size_t> widths);

    char const* Type() const noexcept override { return "concat"; }
    std::vector<std::string> InputPorts() const override;
    std::vector<Shape> InputShapes() const override;
    Shape OutputShape() const override { return Shape::Vector(width_); }

    void Reserve(std::size_t rows) override { output_.assign(rows * width_, 0.F); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

private:
    std::vector<std::size_t> widths_;
    /** @brief Values of one output row: the sum of the input widths. */
    std::size_t width_ = 0;
    std::vector<float> output_;
};

/**
 * @brief Picks features by index: of a vector, or the same ones of every entity of a set.
 * @details An index may appear more than once; its gradients are then summed. The mask of a
 *          set passes through: the entities present do not depend on the features kept.
 */
class SelectNode final : public Node
{
public:
    SelectNode(Shape input, std::vector<std::size_t> indices);
    SelectNode(std::size_t inputs, std::vector<std::size_t> indices);

    char const* Type() const noexcept override { return "select"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {input_}; }
    Shape OutputShape() const override;

    void Reserve(std::size_t rows) override { output_.assign(rows * input_.capacity * indices_.size(), 0.F); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

private:
    Shape input_;
    std::vector<std::size_t> indices_;
    std::vector<float> output_;
};

/**
 * @brief Stacks sets of the same width along the entity axis, masks included.
 * @details E.g. friendly tracks followed by the objective, attended as one set.
 */
class ConcatSetsNode final : public Node
{
public:
    ConcatSetsNode(std::vector<std::size_t> capacities, std::size_t width);

    char const* Type() const noexcept override { return "concat_sets"; }
    std::vector<std::string> InputPorts() const override;
    std::vector<Shape> InputShapes() const override;
    Shape OutputShape() const override { return Shape::Set(capacity_, width_); }

    void Reserve(std::size_t rows) override;
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

private:
    std::vector<std::size_t> capacities_;
    std::size_t width_;
    /** @brief Entities of one output set: the sum of the input capacities. */
    std::size_t capacity_ = 0;
    std::vector<float> values_;
    std::vector<std::uint8_t> mask_;
};

/** @brief Same dense layer applied to every present entity of a set. */
class EntityEncoderNode final : public Node
{
public:
    /**
     * @param capacity Entities per set.
     * @param features Values per entity in the input.
     * @param width Values per encoded entity.
     * @param activation Activation of the dense layer shared by the entities.
     * @param encodeAbsent Encode absent entities too (see EntityEncoder).
     */
    EntityEncoderNode(std::size_t capacity, std::size_t features, std::size_t width, Activation activation,
        bool encodeAbsent = false);

    char const* Type() const noexcept override { return "entity_encoder"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Set(capacity_, features_)}; }
    Shape OutputShape() const override { return Shape::Set(capacity_, encoder_.Width()); }

    void Reserve(std::size_t rows) override { encoder_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { encoder_.Layer().SkipInputGradient(); }
    void Initialize(std::mt19937& rng) override { encoder_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override;

private:
    std::size_t capacity_;
    std::size_t features_;
    EntityEncoder encoder_;
};

/**
 * @brief Scaled dot-product attention of one query over the present entities of a set.
 * @details With separate keys (port "keys", a set of the same shape, e.g. a projection of
 * the entities), the scores read the keys and the output averages the set; without, the
 * entities are their own keys. The mask is the set's.
 */
class MaskedAttentionNode final : public Node
{
public:
    /**
     * @param capacity Entities per set.
     * @param width Values per entity and per query.
     * @param separateKeys True to read the scores from a separate "keys" input (see the class).
     * @param fill Score added to absent entities, the softmax over every entity (see MaskedAttention).
     */
    MaskedAttentionNode(std::size_t capacity, std::size_t width, bool separateKeys = false,
        std::optional<float> fill = std::nullopt);

    char const* Type() const noexcept override { return "masked_attention"; }
    std::vector<std::string> InputPorts() const override;
    std::vector<Shape> InputShapes() const override;
    Shape OutputShape() const override { return Shape::Vector(width_); }

    void Reserve(std::size_t rows) override { attention_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

    /** @brief Attention weights of every row of the last Forward (zero for absent entities), for probes. */
    std::vector<float> const& Weights() const noexcept { return attention_.Weights(); }

private:
    std::size_t capacity_;
    std::size_t width_;
    bool separateKeys_;
    MaskedAttention attention_;
};

/** @brief Mean or maximum over the present entities of a set. */
class MaskedPoolNode final : public Node
{
public:
    /**
     * @param capacity Entities per set.
     * @param width Values per entity.
     * @param mode Mean or maximum over the present entities.
     * @param fill Value of absent entities in a maximum (see MaskedPool).
     */
    MaskedPoolNode(std::size_t capacity, std::size_t width, PoolMode mode, std::optional<float> fill = std::nullopt);

    char const* Type() const noexcept override { return "masked_pool"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Set(capacity_, width_)}; }
    Shape OutputShape() const override { return Shape::Vector(width_); }

    void Reserve(std::size_t rows) override { pool_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;

private:
    std::size_t capacity_;
    std::size_t width_;
    MaskedPool pool_;
};

/**
 * @brief Convolution along a line, on a vector that holds its channels one after the other.
 * @details The output vector holds the filters one after the other: `filters x output length`.
 */
class Conv1dNode final : public Node
{
public:
    /**
     * @param inputs Width of the input vector: `channels` lines of the same length.
     * @param channels Input channels.
     * @param filters Output channels.
     * @param kernel Positions a filter reads.
     * @param stride Positions between two outputs.
     * @param padding How the ends of a line are padded (ConvPadding).
     * @param activation Activation of the outputs.
     * @throws std::invalid_argument when the vector does not split into `channels` lines, or
     *         the kernel is longer than a line.
     */
    Conv1dNode(std::size_t inputs, std::size_t channels, std::size_t filters, std::size_t kernel, std::size_t stride,
        ConvPadding padding, Activation activation);

    char const* Type() const noexcept override { return "conv1d"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(conv_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(conv_.Outputs()); }

    void Reserve(std::size_t rows) override { conv_.Reserve(rows); }
    std::uint64_t ConvolutionSize() const noexcept override { return conv_.PassSize(); }
    void PrepareForInference() noexcept override { conv_.PrepareForInference(); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { conv_.SkipInputGradient(); }
    void Initialize(std::mt19937& rng) override { conv_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override;

private:
    /** @brief Positions of each channel of an input of `inputs` values. */
    static std::size_t LineLength(std::size_t inputs, std::size_t channels);

    Conv1d conv_;
};

/**
 * @brief Convolution over a grid, on a vector that holds its channels one after the other,
 *        each one row after row.
 * @details The output vector holds the filters the same way: `filters x output height x
 * output width`.
 */
class Conv2dNode final : public Node
{
public:
    /**
     * @param inputs Width of the input vector: `channels` grids of `height` rows of `width` values.
     * @param channels Input channels.
     * @param height, width Rows and columns of each grid.
     * @param filters Output channels.
     * @param kernel Side of the square kernel.
     * @param stride Rows and columns between two outputs.
     * @param padding How the borders of a grid are padded (GridPadding).
     * @param activation Activation of the outputs.
     * @throws std::invalid_argument when the vector is not `channels x height x width` values,
     *         or the kernel is larger than a grid.
     */
    Conv2dNode(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width, std::size_t filters,
        std::size_t kernel, std::size_t stride, GridPadding padding, Activation activation);

    char const* Type() const noexcept override { return "conv2d"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(conv_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(conv_.Outputs()); }

    void Reserve(std::size_t rows) override { conv_.Reserve(rows); }
    std::uint64_t ConvolutionSize() const noexcept override { return conv_.PassSize(); }
    void PrepareForInference() noexcept override { conv_.PrepareForInference(); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { conv_.SkipInputGradient(); }
    void Initialize(std::mt19937& rng) override { conv_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override;

private:
    /** @brief The channels, once an input of `inputs` values is known to hold `channels` grids. */
    static std::size_t RequireGrid(std::size_t inputs, std::size_t channels, std::size_t height, std::size_t width);

    Conv2d conv_;
};

/**
 * @brief Recurrent memory (GRU): its output is its state, which the next step starts from.
 * @details The state belongs to whoever runs the graph (a learner, a policy): it binds the
 * state each row starts from (Graph::BindStates) and reads the next one (Graph::ReadStates).
 * Without bound states every row starts from the zero state.
 */
class GruNode final : public Node
{
public:
    GruNode(std::size_t inputs, std::size_t width) : gru_(inputs, width) {}

    char const* Type() const noexcept override { return "gru"; }
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(gru_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(gru_.Width()); }
    std::size_t StateSize() const noexcept override { return gru_.Width(); }
    void BindStates(float const* const* states, std::size_t offset) noexcept override;

    void Reserve(std::size_t rows) override { gru_.Reserve(rows); }
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SkipInputGradient(std::size_t /*port*/) noexcept override { gru_.SkipInputGradient(); }
    void Initialize(std::mt19937& rng) override { gru_.Initialize(rng); }
    void CollectParameters(std::vector<Parameter*>& parameters) override;

private:
    Gru gru_;
    /** @brief States bound by Graph::BindStates (null: zero states) and the place of this node's in them. */
    float const* const* states_ = nullptr;
    std::size_t stateOffset_ = 0;
};

/** @brief Kind of distribution produced by a head node. */
enum class HeadKind : std::uint8_t
{
    Gaussian,
    Bernoulli,
    /** @brief Logits of the categorical decisions, one decision after the other. */
    Categorical,
    Value,
};

/** @brief Where the log standard deviations of a Gaussian head come from. */
struct LogStdSettings final
{
    /** @brief False: learned values, independent of the state; true: a dense layer of the head's input. */
    bool stateDependent = false;
    /** @brief Bounds of a state-dependent log-std (its gradient is zero outside them). */
    float minimum = -20.F;
    float maximum = 2.F;
};

/**
 * @brief Linear output layer: Gaussian means, Bernoulli or categorical logits, or the state value.
 * @details A Gaussian head also owns the log standard deviations of its actions. By
 * default they are parameters independent of the state: not used by Forward (which
 * returns the means) but part of the graph's parameters, so the optimiser updates them
 * with the rest. With LogStdSettings::stateDependent, a second dense layer computes them
 * from the head's input, clamped to [minimum, maximum]: Forward computes them with the
 * means (CurrentLogStd), and the learner gives their gradient (LogStdGradient) before
 * Backward, one row of each per row of the pass.
 */
class HeadNode final : public Node
{
public:
    HeadNode(HeadKind kind, std::size_t inputs, std::size_t outputs, float initialLogStd = 0.F,
        LogStdSettings logStd = {});

    char const* Type() const noexcept override;
    std::vector<std::string> InputPorts() const override { return {"in"}; }
    std::vector<Shape> InputShapes() const override { return {Shape::Vector(dense_.Inputs())}; }
    Shape OutputShape() const override { return Shape::Vector(dense_.Outputs()); }

    void Reserve(std::size_t rows) override;
    Signal Forward(Signal const* inputs, std::size_t rows) override;
    void Backward(float const* outputGradient, float* const* inputGradients, std::size_t rows) override;
    void SelectGradients(Gradients gradients) noexcept override;
    void Initialize(std::mt19937& rng) override;
    void CollectParameters(std::vector<Parameter*>& parameters) override;

    HeadKind Kind() const noexcept { return kind_; }
    Dense& Layer() noexcept { return dense_; }
    /** @brief True when the log-std is computed from the state (LogStdSettings). */
    bool StateDependentLogStd() const noexcept { return logStdDense_ != nullptr; }
    /** @brief Learned log standard deviations of a state-independent Gaussian head (else empty). */
    Parameter& LogStd() noexcept { return logStd_; }
    /** @brief Dense layer of a state-dependent log-std (null otherwise). */
    Dense* LogStdLayer() noexcept { return logStdDense_.get(); }
    /** @brief The limits of a log-std that depends on the state. */
    LogStdSettings const& LogStdBounds() const noexcept { return logStdSettings_; }
    /**
     * @brief Log-std of every component for row `row` of the last Forward: computed from that
     *        row, or learned and the same for every row (Gaussian head).
     */
    float const* CurrentLogStdValues(std::size_t row = 0) const noexcept
    {
        return logStdDense_ != nullptr ? &currentLogStd_[row * dense_.Outputs()] : logStd_.value.data();
    }
    /**
     * @brief Log-std of a component for the first row of the last Forward: computed or learned.
     * @throws std::out_of_range for a component the head does not have.
     */
    float CurrentLogStd(std::size_t component) const;
    /**
     * @brief Gradient of the loss with respect to the state-dependent log-std of the last
     *        Forward, one row per row of the pass, set by the learner before Backward (reset
     *        by Forward).
     */
    std::vector<float>& LogStdGradient() noexcept { return logStdGradient_; }

private:
    HeadKind kind_;
    Dense dense_;
    Parameter logStd_;
    LogStdSettings logStdSettings_;
    std::unique_ptr<Dense> logStdDense_;
    std::vector<float> currentLogStd_;
    std::vector<float> logStdGradient_;
};

/** @brief Identifier of a node inside its graph. */
using NodeId = std::size_t;

/**
 * @brief How a new graph draws its weights (network.json "initialization").
 * @details Uniform, the default: every layer uniform in +/- 1 / sqrt(inputs) (Dense::Initialize).
 * Orthogonal: the dense layers of "dense" and "mlp" blocks get orthogonal weights scaled by
 * the gain of their activation (identity and sigmoid 1, relu, elu and gelu sqrt(2), leaky_relu
 * sqrt(2 / (1 + 0.01^2)), tanh 5/3, as torch.nn.init.calculate_gain where it lists them), the policy heads (Gaussian means, Bernoulli and categorical
 * logits) 0.01, the value head 1; their biases are zero. Every other block (entity encoders,
 * attention, convolutions, gru, components) and a state-dependent log-std keep the uniform
 * initialization, and a learned log-std its initial value. Only a new network is initialized:
 * a loaded checkpoint replaces every weight.
 */
enum class Initialization : std::uint8_t
{
    Uniform,
    Orthogonal,
};

/** @brief Gain of an orthogonal layer followed by `activation`. */
double OrthogonalGain(Activation activation) noexcept;

/** @brief Gain of the orthogonal output layer of a policy head (near-uniform first actions). */
inline constexpr double PolicyHeadGain = 0.01;
/** @brief Gain of the orthogonal output layer of the value head. */
inline constexpr double ValueHeadGain = 1.0;

/**
 * @brief Nodes in topological order with their connections.
 * @details Build it with AddInput and AddNode: a node may only read nodes added before it,
 * so the graph is acyclic by construction (the JSON loader sorts the nodes first). Shapes
 * are checked on every connection, with the node and port named in the error.
 */
class Graph final
{
public:
    Graph() = default;
    Graph(Graph const&) = delete;
    Graph& operator=(Graph const&) = delete;
    Graph(Graph&&) = default;
    Graph& operator=(Graph&&) = default;

    /** @brief Adds an input bound at each Forward, in the order of the AddInput calls. */
    NodeId AddInput(std::string name, Shape shape);

    /** @brief Adds a node reading `sources`, one per input port in port order. */
    NodeId AddNode(std::string name, std::unique_ptr<Node> node, std::vector<NodeId> const& sources);

    /**
     * @brief Declares a graph output, such as a head; outputs are numbered in call order.
     * @details An actor with Gaussian and Bernoulli actions has two outputs.
     */
    void AddOutput(NodeId node);

    /**
     * @brief Storage for passes of up to `rows` rows (one after construction).
     * @details Allocates every buffer of the batch once: Forward and Backward then run any
     * number of rows up to `rows` without allocating. The parameters are unchanged; the last
     * pass is forgotten.
     */
    void Reserve(std::size_t rows);

    /**
     * @brief Values of the states of the recurrent nodes, one after the other in node order;
     *        0 for a graph without memory, which computes each row from that row alone.
     */
    std::size_t StateSize() const noexcept { return stateSize_; }

    /**
     * @brief The states the rows of the following passes start from (graphs with memory).
     * @param states One pointer per row of a pass, valid until the Backward of that pass: a
     *        row with a pointer starts from the StateSize() values it leads to, taken as
     *        constants; a row with a null pointer continues the row before it (the next
     *        step of the same sequence), and Backward then goes back through that row too.
     *        Null: every row starts from the zero states.
     */
    void BindStates(float const* const* states) noexcept;

    /**
     * @brief The states after row `row` of the last Forward: StateSize() values, the states a
     *        following step of that row starts from.
     */
    void ReadStates(std::size_t row, float* states) const noexcept;

    /** @brief Largest number of rows of a pass (Reserve). */
    std::size_t ReservedRows() const noexcept { return reservedRows_; }
    /** @brief Rows of the last Forward. */
    std::size_t Rows() const noexcept { return rows_; }

    /** @brief Values of one row in the outputs and the caches of all the nodes: how the storage of a pass grows with its rows. */
    std::size_t RowSize() const noexcept;
    /** @brief Limit automatic pass storage for convolutions. Always allow one row. */
    std::size_t ConvolutionPassRows(std::size_t requested) const noexcept;
    /** @brief Permanently drop training buffers in blocks that support inference-only use. */
    void PrepareForInference() noexcept;

    std::size_t NodeCount() const noexcept { return nodes_.size(); }
    std::size_t InputCount() const noexcept { return inputs_.size(); }
    /** @brief Shape of input `input`, in AddInput order. */
    Shape InputShape(std::size_t input) const { return inputs_.at(input)->OutputShape(); }
    Node& At(NodeId node) { return *nodes_.at(node).node; }
    std::string const& NameOf(NodeId node) const { return nodes_.at(node).name; }
    /** @brief Identifier of the node called `name`; throws if there is none. */
    NodeId Find(std::string const& name) const;
    std::size_t OutputCount() const noexcept { return outputs_.size(); }
    /** @brief Node of output `output`, e.g. to reach the log-std of a Gaussian head. */
    NodeId OutputId(std::size_t output) const { return OutputNode(output); }
    Shape OutputShape(std::size_t output = 0) const { return nodes_.at(OutputNode(output)).node->OutputShape(); }

    /** @brief How Initialize draws the weights (Uniform unless network.json says otherwise). */
    void SetInitialization(graph::Initialization initialization) noexcept { initialization_ = initialization; }

    /** @brief Initializes every parameter from one generator, in node order (see Initialization). */
    void Initialize(std::mt19937& rng);

    /** @brief Parameter tensors of the whole graph, in node order (stable for checkpoints). */
    std::vector<Parameter*> Parameters();

    /**
     * @brief Zeroes the accumulated gradient of every parameter (before each minibatch).
     * @details The parameter list is rebuilt in storage kept between calls: after the first
     * call this allocates nothing, and nodes added since are still found.
     */
    void ZeroGradients();

    /**
     * @brief Forward pass; `inputs` follows the order of AddInput.
     * @param inputs One signal per graph input, in the order of AddInput.
     * @param rows Rows held by every input, one after the other; at most ReservedRows().
     * @return The first output, valid until the next Forward (see Output for the others).
     */
    Signal Forward(std::vector<Signal> const& inputs, std::size_t rows = 1);

    /** @brief Output `output` of the last Forward: its rows, one after the other. */
    Signal Output(std::size_t output) const { return nodes_[OutputNode(output)].output; }

    /** @brief Backward pass of a graph with a single output; see the general overload. */
    void Backward(float const* outputGradient);

    /**
     * @brief Backward pass of the last Forward from the gradient of every output.
     * @param outputGradients One gradient per output, in AddOutput order, holding one row
     *        per row of the last Forward; null for an output that does not contribute to the
     *        loss.
     * @param count Number of gradients, equal to OutputCount().
     * @details Accumulates parameter gradients, row after row (call ZeroGradients between
     * updates), and leaves the gradient of every node output available through OutputGradient.
     */
    void Backward(float const* const* outputGradients, std::size_t count);

    /**
     * @brief From now on Backward computes the parameter gradients only: a learner that never reads
     *        the gradient of a graph input calls it once, when its graph is complete.
     * @details The nodes with no parameter at or before them are left out, and those that read them
     * no longer compute that part (Node::SkipInputGradient). OutputGradient of such a node is then
     * meaningless. The parameter gradients are the same bits.
     */
    void SkipInputGradients();

    /**
     * @brief Prepares BackwardToParameters and BackwardToInputs, once the graph is complete.
     * @param inputs The graph inputs whose gradient the learner reads (the action a critic values).
     */
    void SeparateGradients(std::vector<std::size_t> const& inputs);
    /** @brief Whether the gradient of an input of SeparateGradients goes through `node`. */
    bool Reached(NodeId node) const { return nodes_.at(node).reached; }

    /**
     * @brief Backward of a graph with one output, for the parameter gradients alone (SeparateGradients).
     * @details The same bits as Backward; the gradients of the inputs are meaningless.
     */
    void BackwardToParameters(float const* outputGradient);
    /**
     * @brief Backward of a graph with one output, for the inputs of SeparateGradients alone (OutputGradient of
     *        their nodes, InputId).
     * @details The same bits as Backward for those inputs. The parameter gradients are meaningless afterwards:
     * call ZeroGradients before accumulating them again.
     */
    void BackwardToInputs(float const* outputGradient) { Differentiate(outputGradient, Gradients::Inputs); }

    /** @brief Node of input `input`, in AddInput order. */
    NodeId InputId(std::size_t input) const;

    /** @brief Output signal of a node during the last Forward (probes). */
    Signal OutputOf(NodeId node) const { return nodes_.at(node).output; }
    /**
     * @brief Gradient of the loss with respect to a node output after the last Backward:
     *        [reserved rows x output size], the first Rows() rows being those of the pass.
     */
    std::vector<float> const& OutputGradient(NodeId node) const { return nodes_.at(node).outputGradient; }

private:
    /** @brief Orthogonal initialization of a dense, mlp or head block; false for any other block. */
    static bool InitializeOrthogonal(Node& node, std::mt19937& rng);


    struct Entry final
    {
        std::string name;
        std::unique_ptr<Node> node;
        std::vector<NodeId> sources;
        std::vector<Signal> inputSignals;
        std::vector<float*> inputGradients;
        /** @brief Values of one output row. */
        std::size_t outputSize = 0;
        std::vector<float> outputGradient;
        Signal output;
        /** @brief Backward leaves this node out (SkipInputGradients). */
        bool skipped = false;
        /** @brief SeparateGradients: no parameter at or before this node. */
        bool constant = false;
        /** @brief SeparateGradients: a parameter before this node. */
        bool passes = false;
        /** @brief SeparateGradients: a wanted input at or before this node. */
        bool reached = false;
    };

    NodeId Append(std::string name, std::unique_ptr<Node> node, std::vector<NodeId> const& sources);

    NodeId OutputNode(std::size_t output) const;

    /** @brief The backward pass of BackwardToParameters (Gradients::Parameters) and BackwardToInputs. */
    void Differentiate(float const* outputGradient, Gradients wanted);

    /** @brief Adds the gradient of a loss to an output (an output may also feed other nodes). */
    void SeedGradient(NodeId node, float const* gradient) noexcept;

    std::vector<Entry> nodes_;
    graph::Initialization initialization_ = graph::Initialization::Uniform;
    std::size_t reservedRows_ = 1;
    /** @brief Rows of the last Forward, which Backward differentiates. */
    std::size_t rows_ = 1;
    /** @brief Storage of ZeroGradients, kept so that it does not allocate at every minibatch. */
    std::vector<Parameter*> zeroedParameters_;
    std::vector<InputNode*> inputs_;
    std::vector<NodeId> outputs_;
    /** @brief The nodes with a state, in node order, and the size of their states together. */
    std::vector<NodeId> recurrent_;
    std::size_t stateSize_ = 0;
};

} // namespace ppokit::graph
