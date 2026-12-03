#include "metalrobo/ArticulatedDynamics.hpp"
#include "metalrobo/WorldPack.hpp"
#include "metalrobo/RobotDescriptionCooker.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
using namespace metalrobo;
namespace fs = std::filesystem;
using Vec = std::vector<double>;

double number(const std::string &s) {
    std::size_t end = 0;
    const double value = std::stod(s, &end);
    if (end != s.size() || !std::isfinite(value))
        throw std::invalid_argument("Expected a finite number: " + s);
    return value;
}

std::vector<std::string> fields(std::string line) {
    if (!line.empty() && line.back() == '\r')
        line.pop_back();
    std::vector<std::string> result;
    std::istringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ','))
        result.push_back(field);
    if (!line.empty() && line.back() == ',')
        result.emplace_back();
    return result;
}

void require(const ArticulatedDynamicsDiagnostics &result) {
    if (!result.succeeded())
        throw std::runtime_error("Native articulated dynamics failed: " +
                                 std::to_string(static_cast<int>(result.status)));
}

struct Payload {
    ArticulatedPointQuery point;
    double mass;
};

// A point payload contributes Jᵀ m (J q̈ + J̇ q̇ − g). The directional
// derivative of native point velocity is taken at fixed q̇. The supported
// fixed-base scalar joints have q̇ = v, including prismatic coordinates.
void addPayload(const EngineModel &model, const Payload &load, const ArticulatedDynamicsConfig &config,
                const Vec &q, const Vec &v, const Vec &a, double supportZ, Vec &effort) {
    const auto n = v.size();
    Vec jac(3 * n), scratch(3 * n);
    std::array<ArticulatedPointKinematics, 1> point{}, plus{}, minus{};
    auto evaluate = [&](const Vec &state, auto &out, Vec &j) {
        require(computeArticulatedPointJacobians(model, 0, state, v, {&load.point, 1}, out, j, config));
    };
    evaluate(q, point, jac);
    std::array<double, 3> acceleration{};
    double speed = 0;
    for (double velocity : v)
        speed = std::max(speed, std::abs(velocity));
    if (speed > 0) {
        const double h = 1e-5 / std::max(1.0, speed);
        Vec forward(q), backward(q);
        for (std::size_t k = 0; k < n; ++k) {
            forward[k] += h * v[k];
            backward[k] -= h * v[k];
        }
        evaluate(forward, plus, scratch);
        evaluate(backward, minus, scratch);
        for (int axis = 0; axis < 3; ++axis)
            acceleration[axis] = (plus[0].linearVelocity[axis] - minus[0].linearVelocity[axis]) / (2 * h);
    }
    for (int axis = 0; axis < 3; ++axis) {
        for (std::size_t k = 0; k < n; ++k)
            acceleration[axis] += jac[axis * n + k] * a[k];
        const double force = load.mass * (acceleration[axis] - config.gravity[axis]) - (axis == 2 ? supportZ : 0.0);
        for (std::size_t k = 0; k < n; ++k)
            effort[k] += jac[axis * n + k] * force;
    }
}
} // namespace

int numiJointEffort(int argc, const char *const *argv) {
    if (argc < 5)
        throw std::invalid_argument("--joint-effort PROJECT STATES.csv EFFORT.csv [--link-side] "
                                    "[--point-load BODY KG X Y Z] [--payload-schedule] [--gravity GX GY GZ]");
    fs::path source = argv[2], input = argv[3], output = argv[4];
    if (source.extension() == ".numiproject") {
        auto robot = source / "robot.worldpack", panda = source / "tabletop.worldpack";
        if (fs::is_regular_file(robot) == fs::is_regular_file(panda))
            throw std::invalid_argument("Expected one cooked robot or tabletop world in the project.");
        source = fs::is_regular_file(robot) ? robot : panda;
    }
    if (output.extension() != ".csv" ||
        (fs::exists(output) && (fs::equivalent(output, input) || fs::equivalent(output, source))))
        throw std::invalid_argument("Choose a separate .csv output file.");
    MRWorldPack pack;
    auto &model = pack.family.worldTemplate.engineModel;
    auto extension = source.extension().string();
    std::transform(extension.begin(), extension.end(), extension.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (extension == ".urdf") {
        if (fs::file_size(source) > 64u * 1024u * 1024u)
            throw std::invalid_argument("URDF exceeds 64 MiB.");
        RobotDescriptionCookOptions options;
        options.prescribedMotionOnly = true;
        auto read = cookRobotDescriptionFiles(source, {}, model, options);
        if (!read.succeeded())
            throw std::invalid_argument(read.message + " " + read.element);
    } else {
        auto read = readWorldPack(source, pack);
        if (!read.succeeded())
            throw std::runtime_error(read.message);
    }
    if (model.articulations.size() != 1)
        throw std::invalid_argument("Expected one fixed-base articulation in the world.");
    const auto &art = model.articulations.front();
    if (art.rootType != MR_ROOT_FIXED || !art.nv || art.nq != art.nv)
        throw std::invalid_argument("Joint effort requires a fixed base and scalar moving joints.");
    if (art.firstBody > model.bodyNames.size() ||
        art.bodyCount > model.bodyNames.size() - art.firstBody ||
        art.firstJoint > model.jointNames.size() ||
        art.jointCount > model.jointNames.size() - art.firstJoint)
        throw std::invalid_argument("Incomplete articulation body or joint names.");
    ArticulatedDynamicsConfig config;
    const auto g = model.world.gravityAndTimestep;
    config.gravity = {g.x, g.y, g.z};
    std::optional<Payload> load;
    bool scheduled = false;
    bool gravityOverride = false;
    bool linkSide = false;
    for (int i = 5; i < argc;) {
        const std::string option = argv[i++];
        if (option == "--link-side" && !linkSide) {
            linkSide = true;
            config.applyBodyDamping = false;
        } else if (option == "--payload-schedule" && !scheduled) {
            scheduled = true;
        } else if (option == "--gravity" && !gravityOverride && i + 3 <= argc) {
            for (auto &value : config.gravity)
                value = number(argv[i++]);
            gravityOverride = true;
        } else if (option == "--point-load" && !load && i + 5 <= argc) {
            const std::string body = argv[i++];
            auto first = model.bodyNames.begin() + art.firstBody, last = first + art.bodyCount;
            auto found = std::find(first, last, body);
            if (found == last)
                throw std::invalid_argument("Unknown articulated body: " + body);
            Payload payload{};
            payload.point.bodyIndex = static_cast<std::uint32_t>(found - model.bodyNames.begin());
            payload.mass = number(argv[i++]);
            if (payload.mass < 0)
                throw std::invalid_argument("Payload mass must be nonnegative.");
            for (auto &x : payload.point.localPoint)
                x = number(argv[i++]);
            load = payload;
        } else
            throw std::invalid_argument("Invalid or repeated joint-effort option: " + option);
    }
    if (fs::file_size(input) > 128u * 1024u * 1024u)
        throw std::invalid_argument("State table exceeds 128 MiB.");
    std::ifstream in(input);
    std::string line;
    if (!std::getline(in, line))
        throw std::invalid_argument("Missing motion CSV header.");
    auto header = fields(line);
    std::map<std::string, std::size_t> index;
    for (std::size_t i = 0; i < header.size(); ++i) {
        if (!index.emplace(header[i], i).second)
            throw std::invalid_argument("Duplicate CSV column: " + header[i]);
    }
    auto column = [&](const std::string &name) {
        auto it = index.find(name);
        if (it == index.end())
            throw std::invalid_argument("Missing CSV column: " + name);
        return it->second;
    };
    const auto time = column("time_s");
    std::optional<std::size_t> attachment;
    std::optional<std::size_t> support;
    if (scheduled) {
        if (!load)
            throw std::invalid_argument("A payload schedule requires --point-load BODY KG X Y Z.");
        attachment = column("payload_attached");
        if (index.contains("payload_support_z_N"))
            support = column("payload_support_z_N");
    }
    const bool moving = std::any_of(header.begin(), header.end(), [](const auto &h) {
        return h.starts_with("v.") || h.starts_with("a.");
    });
    struct Columns {
        std::size_t q{}, v{}, a{};
        std::string effort;
    };
    std::vector<Columns> columns(art.nv);
    for (std::size_t i = art.firstJoint; i < art.firstJoint + art.jointCount; ++i) {
        const auto &joint = model.joints.at(i);
        if (!joint.nv && !joint.nq)
            continue;
        if (joint.nv != 1 || joint.nq != 1 || joint.qOffset - art.qOffset != joint.vOffset - art.vOffset)
            throw std::invalid_argument(
                "Expected matching scalar configuration and velocity coordinates.");
        auto &c = columns.at(joint.vOffset - art.vOffset);
        const auto &name = model.jointNames.at(i);
        if (name.empty() || name.find_first_of(",\"\r\n") != std::string::npos)
            throw std::invalid_argument("Joint name cannot be represented in the state CSV.");
        if (!c.effort.empty())
            throw std::invalid_argument("Duplicate articulated coordinate.");
        c.q = column("q." + name);
        if (moving) {
            c.v = column("v." + name);
            c.a = column("a." + name);
        }
        c.effort = (joint.jointType == MR_JOINT_PRISMATIC ? "force_N." : "torque_Nm.") + name;
    }
    if (std::any_of(columns.begin(), columns.end(), [](const Columns &c) { return c.effort.empty(); }))
        throw std::invalid_argument("Missing joint for an articulated coordinate.");
    // Commit a complete result or preserve the user's previous result.
    auto temp = output;
    temp += ".tmp.XXXXXX";
    auto tempName = temp.string();
    int descriptor = mkstemp(tempName.data());
    if (descriptor < 0)
        throw std::runtime_error("Cannot create output beside the selected destination.");
    close(descriptor);
    struct Cleanup {
        fs::path file;
        ~Cleanup() {
            std::error_code ec;
            fs::remove(file, ec);
        }
    } cleanup{tempName};
    std::ofstream out(tempName);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17) << "time_s";
    for (const auto &c : columns)
        out << ',' << c.effort;
    out << '\n';
    Vec q(art.nq), v(art.nv), a(art.nv), tau(art.nv);
    double previous = -std::numeric_limits<double>::infinity();
    std::size_t rows = 0;
    while (std::getline(in, line)) {
        if (++rows > 100000)
            throw std::invalid_argument("Use at most 100,000 samples.");
        auto row = fields(line);
        if (row.size() != header.size())
            throw std::invalid_argument("Incorrect field count at sample " + std::to_string(rows));
        const double t = number(row[time]);
        if (t <= previous)
            throw std::invalid_argument("Sample times must increase.");
        previous = t;
        for (std::size_t k = 0; k < columns.size(); ++k) {
            const auto &c = columns[k];
            q[k] = number(row[c.q]);
            if (moving) {
                v[k] = number(row[c.v]);
                a[k] = number(row[c.a]);
            }
        }
        require(computeArticulatedInverseDynamics(model, 0, q, v, a, {}, tau, config));
        // The link-side sensor is downstream of the motor and gearbox.
        // Remove the reflected rotor inertia included by native inverse dynamics.
        if (linkSide) {
            for (std::size_t k = 0; k < tau.size(); ++k)
                tau[k] -= static_cast<double>(model.dofs.at(art.vOffset + k).drive.z) * a[k];
        }
        bool attached = true;
        if (attachment) {
            const double state = number(row[*attachment]);
            if (state != 0 && state != 1)
                throw std::invalid_argument("payload_attached must be 0 or 1 at sample " + std::to_string(rows));
            attached = state == 1;
        }
        const double supportZ = support ? number(row[*support]) : 0.0;
        if (supportZ < 0 || (!attached && supportZ != 0))
            throw std::invalid_argument("Upward support must be nonnegative and zero for detached samples.");
        if (attached && load && (load->mass > 0 || supportZ > 0))
            addPayload(model, *load, config, q, v, a, supportZ, tau);
        out << t;
        for (double value : tau) {
            if (!std::isfinite(value))
                throw std::runtime_error("Non-finite joint effort.");
            out << ',' << value;
        }
        out << '\n';
    }
    if (in.bad() || !rows)
        throw std::invalid_argument("Incomplete or empty motion data.");
    out.close();
    fs::rename(tempName, output);
    return 0;
}
