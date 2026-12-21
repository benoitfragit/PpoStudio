#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <system_error>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <nlohmann/json.hpp>
#include "ppokit/graph/graph.hpp"
#include "ppokit/environment/environment_library.hpp"
#include "ppokit/schema/task_schema.hpp"
#include "ppokit/view/replay.hpp"

namespace {
using Json = nlohmann::json;
constexpr auto Limit = 512 * 1024;
// Bound activations and weights before f32 conversion so tanh cannot hide affine overflow.
constexpr double GraphMagnitudeLimit = 1e6;
template<std::size_t N> using Vec = std::array<double,N>;
template<std::size_t N,std::size_t M> using Mat = std::array<Vec<M>,N>;

[[noreturn]] void reject(const std::string& field) { throw std::invalid_argument("invalid " + field); }

double number(const Json& item, const std::string& field) {
    if (!item.is_number()) reject(field);
    const auto v = item.get<double>();
    if (!std::isfinite(v)) reject(field);
    return v;
}

template<std::size_t N> Vec<N> vector(const Json& item, const std::string& field) {
    if (!item.is_array() || item.size()!=N) reject(field + " shape");
    Vec<N> vec{};
    for (std::size_t i=0;i<N;++i) vec[i]=number(item[i],field);
    return vec;
}

template<std::size_t N,std::size_t M> Mat<N,M> matrix(const Json& item, const std::string& field) {
    if (!item.is_array() || item.size()!=N) reject(field + " shape");
    Mat<N,M> mat{};
    for (std::size_t i=0;i<N;++i) mat[i]=vector<M>(item[i],field);
    return mat;
}

Json load_json(const std::filesystem::path& path) {
    std::ifstream in(path,std::ios::binary|std::ios::ate);
    const auto size = in.tellg();
    if (!in || size<=0 || size>Limit) reject("model file size or path");
    std::string content(static_cast<std::size_t>(size), '\0');
    in.seekg(0);
    if (!in.read(content.data(),static_cast<std::streamsize>(content.size())) || in.peek()!=std::char_traits<char>::eof())
        reject("model read");
    if (content.find('\0')!=std::string::npos) reject("raw NUL in model JSON");
    std::set<std::string> keys;
    const auto callback = [&keys](int depth,Json::parse_event_t event,Json& parsed) {
        if (depth>5 || (event==Json::parse_event_t::object_start && depth!=0)) reject("model JSON nesting");
        if (event==Json::parse_event_t::key && !keys.insert(parsed.get<std::string>()).second) reject("duplicate model key");
        return true;
    };
    return Json::parse(content, callback);
}

void require_fixed(const Json& j) {
    if (!j.is_object() || j.size()!=12 || j.at("schema")!="ps15j.binary-mlp/1") reject("model schema");
    if (j.at("feature_order")!=Json::array({"ball_x","ball_y","ball_vx","ball_vy","paddle_x"})) reject("feature order");
    const auto& labels=j.at("action_labels");
    if (!labels.is_array() || labels.size()!=2 || !labels[0].is_number_integer() || !labels[1].is_number_integer()
        || labels[0]!=0 || labels[1]!=2) reject("action labels");
    const auto protocol=j.at("protocol_sha256").get<std::string>();
    if (protocol.size()!=64 || protocol.find_first_not_of("0123456789abcdef")!=std::string::npos) reject("protocol SHA-256 metadata");
    if (!j.at("epochs").is_number_integer() || number(j.at("epochs"),"epochs")<=0 || number(j.at("fit_elapsed_s"),"fit elapsed")<0)
        reject("fit metadata");
    const auto& majority=j.at("majority_action");
    if (!majority.is_number_integer() || (majority!=0 && majority!=2)) reject("majority metadata");
    const auto& counts=j.at("train_counts");
    if (!counts.is_array() || counts.size()!=3 || !counts[0].is_number_unsigned() || !counts[1].is_number_unsigned()
        || !counts[2].is_number_unsigned() || counts[1]!=0) reject("training-count metadata");
    const auto left=counts[0].get<Json::number_unsigned_t>(), right=counts[2].get<Json::number_unsigned_t>();
    if (left<=0 || right<=0 || majority!=(right>left ? 2 : 0)) reject("training-count consistency");
    if (!j.at("weights").is_array() || j.at("weights").size()!=3 || !j.at("bias").is_array() || j.at("bias").size()!=3)
        reject("layer count");
}

namespace g = ppokit::graph;

float f32(double d) {
    if (!std::isfinite(d) || std::abs(d)>GraphMagnitudeLimit)
        reject("f32 magnitude (above 1e6 or non-finite)");
    return static_cast<float>(d);
}

template<std::size_t N,std::size_t M>
void put(g::Parameter& wp, g::Parameter& bp, const Mat<N,M>& w,const Vec<M>& b) {
    if (wp.value.size()!=N*M || bp.value.size()!=M) reject("native parameter shape");
    for (std::size_t out=0;out<M;++out) {
        bp.value[out]=f32(b[out]);
        for (std::size_t in=0;in<N;++in) wp.value[out*N+in]=f32(w[in][out]);
    }
}

// This wrapper only binds/normalizes data and decodes the scalar. All affine and
// tanh work is executed by existing PPOKit Graph::Forward.
class ImitationPolicy {
public:
    explicit ImitationPolicy(const std::filesystem::path& path) : signals_{{scaled_.data(),nullptr}} {
        const auto j=load_json(path); require_fixed(j);
        center_=vector<5>(j.at("mean"),"mean"); scale_=vector<5>(j.at("std"),"std");
        for (const double s:scale_) if (!(s>0)) reject("normalization scale");
        const auto input=graph_.AddInput("observation_normalized",g::Shape::Vector(5));
        const auto hidden=graph_.AddNode("hidden",std::make_unique<g::MlpNode>(5,2,32,g::Activation::Tanh),{input});
        const auto out=graph_.AddNode("binary_raw",std::make_unique<g::DenseNode>(32,1,g::Activation::Identity),{hidden});
        graph_.AddOutput(out); graph_.Reserve(1);
        const auto params=graph_.Parameters();
        if (params.size()!=6) reject("native tensor count");
        const auto& w=j.at("weights"); const auto& b=j.at("bias");
        put(*params[0],*params[1],matrix<5,32>(w[0],"W0"),vector<32>(b[0],"B0"));
        put(*params[2],*params[3],matrix<32,32>(w[1],"W1"),vector<32>(b[1],"B1"));
        put(*params[4],*params[5],matrix<32,1>(w[2],"W2"),vector<1>(b[2],"B2"));
    }
    float Score(const Vec<5>& raw) {
        for (std::size_t i=0;i<raw.size();++i) {
            if (!std::isfinite(raw[i])) reject("observation");
            scaled_[i]=f32((raw[i]-center_[i])/scale_[i]);
        }
        const float score=graph_.Forward(signals_).values[0];
        if (!std::isfinite(score)) reject("output score");
        return score;
    }
private:
    g::Graph graph_;
    Vec<5> center_{},scale_{};
    std::array<float,5> scaled_{};
    std::vector<g::Signal> signals_;
};



namespace fs = std::filesystem;
namespace env = ppokit::environment;
namespace schema = ppokit::schema;
namespace runtime = ppokit::runtime;
constexpr auto *Usage = "usage: ppokit-pong-imitation --project DIR --model FILE [--environment FILE] "
                        "[--first-seed N] [--episodes N] [--speed S] [--replay-dir NEW_DIR]";
constexpr std::array<double,2> Weights {1.0,1.0};
constexpr auto MaxEpisodes=128U;
constexpr auto EpisodeSteps=1000U;
const std::vector<std::string> ObservationFields {"ball_x","ball_y","ball_vx","ball_vy","paddle_x"};

struct Options {
    fs::path project, model, environment, replayDirectory;
    std::uint32_t firstSeed=1U, episodes=1U;
    std::optional<double> speed;
};

template<typename T> T numeric(std::string_view text,const std::string& flag) {
    T value{};
    const auto* end=text.data()+text.size();
    const auto r=std::from_chars(text.data(),end,value);
    if (r.ec!=std::errc{} || r.ptr!=end) reject(flag);
    return value;
}

Options Parse(int argc,char** argv) {
    Options options;
    std::set<std::string> used;
    for (int i=1;i<argc;++i) {
        std::string flag(argv[i]);
        if (++i==argc || !used.insert(flag).second || std::string_view(argv[i]).empty()) reject(flag);
        if (flag=="--project") options.project=fs::u8path(argv[i]);
        else if (flag=="--model") options.model=fs::u8path(argv[i]);
        else if (flag=="--environment") options.environment=fs::u8path(argv[i]);
        else if (flag=="--replay-dir") options.replayDirectory=fs::u8path(argv[i]);
        else if (flag=="--first-seed") options.firstSeed=numeric<std::uint32_t>(argv[i],flag);
        else if (flag=="--episodes") options.episodes=numeric<std::uint32_t>(argv[i],flag);
        else if (flag=="--speed") options.speed=numeric<double>(argv[i],flag);
        else reject(flag);
    }
    if (options.project.empty() || options.model.empty()) reject("required --project and --model");
    if (!options.episodes || options.episodes>MaxEpisodes ||
        options.firstSeed>std::numeric_limits<std::uint32_t>::max()-(options.episodes-1)) reject("seed or episode range");
    if (options.speed && (!std::isfinite(*options.speed) || *options.speed<0.015 || *options.speed>0.035)) reject("Pong speed (0.015 to 0.035)");
    if (!options.replayDirectory.empty() && options.episodes!=1) reject("replay requires one episode");
    return options;
}

void VerifyPong(const schema::TaskSchema& task) {
    if (task.name!="pong" || !task.contract.empty() || task.minimumAgents!=1 || task.maximumAgents!=1 ||
        task.observation.size!=ObservationFields.size() || task.actions.size()!=1 || !task.activities.empty() ||
        task.metrics.size()!=1 || task.metrics.front().name!="success" || task.metrics.front().kind!=schema::MetricKind::Flag ||
        task.rewards.size()!=2 || task.rewards[0].name!="Hit" || task.rewards[1].name!="Miss" ||
        task.rewards[0].weight!=1. || task.rewards[1].weight!=1. || task.rewards[0].potential || task.rewards[1].potential ||
        !task.world || task.world->size!=7) reject("bundled Pong task");
    std::vector<std::string> fields;
    for (const auto& group:task.observation.groups) {
        if (group.isSet || group.capacity!=1 || group.normalization.mode!=ppokit::core::ObservationNormalization::None) reject("Pong observation layout");
        fields.insert(fields.end(),group.featureNames.begin(),group.featureNames.end());
    }
    const auto& a=task.actions.front();
    if (fields!=ObservationFields || a.name!="move" || a.componentNames!=std::vector<std::string>{"move"} ||
        a.head!=schema::ActionHead::Categorical || a.categories!=3 || a.maskOffset) reject("Pong actor observation or action layout");
}

namespace view = ppokit::view;

// Own only the directory we exclusively created; no recursive removal, and no
// overwrite of an existing name (including a dangling symlink).
class ReplayDestination final {
public:
    ReplayDestination(const fs::path& requested, const fs::path& project)
        : directory_(NewDirectory(requested,project)), file_(directory_/"pong.ppkr.partial"), final_(directory_/"pong.ppkr") {
        if (!fs::create_directory(directory_)) reject("existing replay directory");
    }
    ReplayDestination(const ReplayDestination&)=delete;
    ReplayDestination& operator=(const ReplayDestination&)=delete;
    ~ReplayDestination() {
        if (committed_) return;
        std::error_code ec;
        if (published_ && fs::equivalent(file_,final_,ec)) fs::remove(final_,ec);
        if (writing_ && fs::is_regular_file(fs::symlink_status(file_,ec))) fs::remove(file_,ec);
        fs::remove(directory_,ec);
    }
    const fs::path& BeginFile() {
        if (fs::symlink_status(file_).type()!=fs::file_type::not_found) reject("existing replay file");
        writing_=true;
        return file_;
    }
    const fs::path& File() const noexcept { return file_; }
    void Publish() {
        // Unlike rename on POSIX, the hard link cannot replace an existing name.
        // Both names are in the same newly-created directory, on the same filesystem.
        fs::create_hard_link(file_,final_);
        published_=true;
        if (!fs::remove(file_)) reject("replay temporary file cleanup");
        committed_=true;
    }
private:
    static fs::path NewDirectory(const fs::path& requested, const fs::path& project) {
        const auto absolute=fs::absolute(requested);
        const auto name=absolute.filename();
        if (name.empty() || name=="." || name=="..") reject("replay directory name");
        const auto inputParent=absolute.parent_path();
        const auto parent=fs::canonical(inputParent);
        if (!fs::is_directory(parent) || parent!=inputParent.lexically_normal()) reject("aliased replay parent directory");
        for (auto ancestor=parent;; ancestor=ancestor.parent_path()) {
            if (fs::equivalent(ancestor,project)) reject("replay directory inside Pong project");
            if (ancestor==ancestor.parent_path()) break;
        }
        const auto result=parent/name;
        if (fs::symlink_status(result).type()!=fs::file_type::not_found) reject("existing replay directory or link");
        return result;
    }
    fs::path directory_,file_,final_;
    bool writing_=false,published_=false,committed_=false;
};

std::vector<view::ReplayGroup> ReplayGroups(const schema::TaskSchema& task) {
    const auto& groups=task.world->groups;
    const std::array<std::string,3> names {"ball","paddle","score"};
    const std::array<std::vector<std::string>,3> fields {
        std::vector<std::string>{"ball_court_x","ball_court_y"},
        std::vector<std::string>{"paddle_court_x","paddle_half_width"},
        std::vector<std::string>{"hits","goal_hits","missed"}};
    if (groups.size()!=names.size()) reject("Pong replay world groups");
    std::vector<view::ReplayGroup> result;
    for (std::size_t i=0,offset=0;i<groups.size();++i) {
        const auto& group=groups[i];
        if (group.name!=names[i] || group.featureNames!=fields[i] || group.isSet ||
            group.capacity!=1 || group.Size()!=fields[i].size() || group.offset!=offset) reject("Pong replay world layout");
        result.push_back({group.name,static_cast<std::uint32_t>(group.Size()),offset});
        offset+=group.Size();
    }
    return result;
}

Json Play(env::Environment& game,ImitationPolicy& policy,const Options& options,std::uint32_t seed,std::uint32_t index,
          view::ReplayWriter* replay) {
    std::array<float,5> observation{};
    std::array<float,7> world{};
    auto* worldData=replay ? world.data() : nullptr;
    const auto record=[&](std::uint32_t step) {
        if (replay && (!std::all_of(world.begin(),world.end(),[](float v){return std::isfinite(v);}) ||
            !replay->Write(index,step,1,world.data()))) reject("Pong replay frame write");
    };
    std::uint8_t available=0;
    double reward=0, total=0;
    std::array<double,2> channels{};
    std::array<unsigned,3> counts{};
    game.SetLearning(false);
    game.RestoreTrainingState("");
    game.SetWeights(Weights.data());
    if (options.speed) game.ApplyCurriculumStage("imitation-example",Json{{"ball_speed",{*options.speed,*options.speed}}}.dump());
    game.ResetEvaluation(seed,index,options.episodes,observation.data(),&available,worldData);
    record(0);
    const double measuredSpeed=0.025*std::hypot(static_cast<double>(observation[2]),static_cast<double>(observation[3]));
    if (!std::isfinite(measuredSpeed) || std::abs(measuredSpeed-options.speed.value_or(0.025))>1e-8) reject("Pong reset speed");
    for (unsigned i=0;i<EpisodeSteps;++i) {
        if (available!=1) reject("Pong unavailable agent");
        Vec<5> input{}; std::copy(observation.begin(),observation.end(),input.begin());
        const auto move=policy.Score(input)>=0.F ? 2U : 0U;
        ++counts[move]; const float actionValue=static_cast<float>(move);
        const auto end=game.Step(&actionValue,observation.data(),&available,worldData,&reward,channels.data());
        const bool ended=runtime::EndsEpisode(end);
        if (!std::isfinite(reward)) reject("Pong reward");
        total+=reward;
        if (!ended) game.BeginStep(observation.data(),&available,worldData);
        record(i+1);
        if (ended) {
            double success=0.; game.EpisodeMetrics(&success);
            if (success!=0. && success!=1.) reject("Pong success metric");
            return {{"seed",seed},{"success",success==1.},{"steps",i+1},{"return",total},
                    {"truncated",end==runtime::StepEnd::Truncated},{"action_counts",counts},{"reset_speed",measuredSpeed}};
        }
    }
    reject("Pong episode step limit");
}
} // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string_view(argv[1])=="--help") {std::cout<<Usage<<'\n';return 0;}
    try {
        const auto options=Parse(argc,argv);
        const auto project=fs::absolute(options.project);
        const auto task=schema::LoadTaskSchema(project/"task.json"); VerifyPong(task);
        const auto requested=fs::absolute(options.environment.empty() ? project/PPOSTUDIO_PONG_ENV_FILE : options.environment);
        if (!fs::is_regular_file(requested)) reject("Pong environment file");
        const auto path=fs::canonical(requested);
        ImitationPolicy policy(options.model);
        const auto library=env::EnvironmentLibrary::Open(path.string());
        if (library->Path()!=path) reject("loaded Pong environment path");
        const auto& info=library->Info();
        if (!info.task || std::string_view(info.task)!="pong" || info.agentCapacity!=1 || info.observationSize!=5 ||
            info.actionSize!=1 || info.rewardChannels!=2 || info.worldSize!=7 || info.metricCount!=1) reject("bundled Pong environment ABI payload");
        library->VerifyTaskContract(schema::SemanticHash(task));
        std::unique_ptr<ReplayDestination> destination;
        std::unique_ptr<view::ReplayWriter> replay;
        if (!options.replayDirectory.empty()) {
            auto groups=ReplayGroups(task);
            destination=std::make_unique<ReplayDestination>(options.replayDirectory,project);
            replay=std::make_unique<view::ReplayWriter>(destination->BeginFile(),std::move(groups),7,1);
        }
        Json episodes=Json::array(); unsigned wins=0;
        for (std::uint32_t index=0;index<options.episodes;++index) {
            const auto seed=options.firstSeed+index;
            env::Environment game(library,project,seed);
            auto report=Play(game,policy,options,seed,index,replay.get());
            wins+=report.at("success").get<bool>(); episodes.push_back(std::move(report));
        }
        if (replay) {
            replay.reset();
            const auto frames=view::ReadReplay(destination->File());
            if (frames.size()!=static_cast<std::size_t>(episodes[0].at("steps").get<unsigned>())+1) reject("replay frame count");
            for (std::size_t i=0;i<frames.size();++i)
                if (frames[i].episode!=0 || frames[i].step!=i) reject("replay frame order");
            destination->Publish();
        }
        std::cout << Json{{"scope","experimental binary Pong inference"},{"wins",wins},
                          {"episode_count",options.episodes},{"requested_speed",options.speed.value_or(0.025)},
                          {"episodes",std::move(episodes)}}.dump(2) << '\n';
        if (!std::cout) reject("Pong report output");
        return 0;
    } catch (const std::exception& e) {std::cerr<<"ppokit-pong-imitation: "<<e.what()<<'\n';return 1;}
}
