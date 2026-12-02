#include "SerialArmTask.hpp"
#include "metalrobo/Collision.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace metalrobo {
using V3 = simd_double3;
namespace {
struct ArmColliderPose {
    V3 center, axis, extents;
};
// Translational support of the two round primitives. The portal refinement
// follows the existing Metal narrow phase (libccd notice in THIRD_PARTY_NOTICES).
struct ArmSupport {
    V3 difference, midpoint;
};
static V3 supportRound(const ArmColliderPose& p, const MRShapeGPU& s, V3 unitDirection) {
    const double projection = simd_dot(p.axis, unitDirection);
    const double halfLength = s.dimensions.y, radius = s.dimensions.x;
    const V3 cap = p.center + p.axis * (projection >= 0 ? halfLength : -halfLength);
    if (s.shapeType == MR_SHAPE_CAPSULE)
        return cap + radius * unitDirection;
    const V3 radial = unitDirection - p.axis * projection;
    return simd_length_squared(radial) > 1e-24 ? cap + radius * simd_normalize(radial) : cap;
}
// Closest point to the origin on the portal facet, expressed in barycentric coordinates.
static V3 closestWeights(V3 a, V3 b, V3 c) {
    const V3 e = b - a, f = c - a, n = simd_cross(e, f);
    const double squared = simd_length_squared(n);
    if (squared > 1e-32) {
        const double v = simd_dot(simd_cross(-a, f), n) / squared;
        const double w = simd_dot(simd_cross(e, -a), n) / squared;
        if (v >= 0 && w >= 0 && v + w <= 1)
            return {1 - v - w, v, w};
    }
    V3 vertices[3] = {a, b, c}, best{1, 0, 0};
    double distance = simd_length_squared(a);
    for (unsigned i = 0; i < 3; ++i) {
        const unsigned j = (i + 1) % 3;
        const V3 edge = vertices[j] - vertices[i];
        const double length = simd_length_squared(edge);
        if (length == 0)
            continue;
        const double t = std::clamp(-simd_dot(vertices[i], edge) / length, 0., 1.);
        const double d = simd_length_squared(vertices[i] + t * edge);
        if (d < distance) {
            distance = d;
            best = {};
            best[i] = 1 - t;
            best[j] = t;
        }
    }
    return best;
}
static MRStepStatusCode intersectRound(const ArmColliderPose& a, const MRShapeGPU& sa,
                                       const ArmColliderPose& b, const MRShapeGPU& sb, V3& midpoint,
                                       V3& normal, double& separation) {
    separation = 1;
    const auto support = [&](V3 unit) {
        const V3 wa = supportRound(a, sa, unit), wb = supportRound(b, sb, -unit);
        return ArmSupport{wa - wb, (wa + wb) * 0.5};
    };
    const double tolerance =
        1e-9 * (1 + double(sa.dimensions.x + sa.dimensions.y + sb.dimensions.x + sb.dimensions.y));
    V3 interior = a.center - b.center;
    if (simd_length_squared(interior) < tolerance * tolerance)
        interior = {tolerance, 0, 0};
    auto direction = simd_normalize(-interior);
    ArmSupport v1 = support(direction), v2{}, v3{};
    if (simd_dot(v1.difference, direction) < 0)
        return MR_STEP_SUCCESS;
    V3 side = simd_cross(interior, v1.difference);
    if (simd_length_squared(side) < 1e-30) {
        normal = direction;
        midpoint = v1.midpoint;
        separation = -simd_dot(v1.difference, direction);
        return MR_STEP_SUCCESS;
    }
    direction = simd_normalize(side);
    v2 = support(direction);
    if (simd_dot(v2.difference, direction) < 0)
        return MR_STEP_SUCCESS;
    side = simd_cross(v1.difference - interior, v2.difference - interior);
    if (simd_dot(side, interior) > 0) {
        std::swap(v1, v2);
        side = -side;
    }
    for (unsigned i = 0;; ++i) {
        if (i == 96 || simd_length_squared(side) < 1e-30)
            return MR_STEP_DID_NOT_CONVERGE;
        direction = simd_normalize(side);
        v3 = support(direction);
        if (simd_dot(direction, v3.difference) < 0)
            return MR_STEP_SUCCESS;
        if (simd_dot(simd_cross(v1.difference, v3.difference), interior) < 0)
            v2 = v3;
        else if (simd_dot(simd_cross(v3.difference, v2.difference), interior) < 0)
            v1 = v3;
        else
            break;
        side = simd_cross(v1.difference - interior, v2.difference - interior);
    }
    for (unsigned i = 0; i < 128; ++i) {
        side = simd_cross(v2.difference - v1.difference, v3.difference - v1.difference);
        if (simd_length_squared(side) < 1e-30)
            return MR_STEP_DID_NOT_CONVERGE;
        direction = simd_normalize(side);
        const auto next = support(direction);
        const double upper = simd_dot(direction, next.difference), lower = simd_dot(direction, v1.difference);
        if (upper < 0)
            return MR_STEP_SUCCESS;
        if (upper - lower < tolerance) {
            if (lower < 0)
                return MR_STEP_SUCCESS;
            const V3 w = closestWeights(v1.difference, v2.difference, v3.difference);
            midpoint = w.x * v1.midpoint + w.y * v2.midpoint + w.z * v3.midpoint;
            const V3 delta = w.x * v1.difference + w.y * v2.difference + w.z * v3.difference;
            const double distance = simd_length(delta);
            normal = distance > tolerance ? delta / distance : direction;
            separation = -distance;
            return MR_STEP_SUCCESS;
        }
        const V3 split = simd_cross(next.difference, interior);
        if (simd_dot(v1.difference, split) > 0) {
            if (simd_dot(v2.difference, split) > 0)
                v1 = next;
            else
                v3 = next;
        } else if (simd_dot(v3.difference, split) > 0)
            v2 = next;
        else
            v1 = next;
    }
    return MR_STEP_DID_NOT_CONVERGE;
}

// A capsule is the spherical offset of a line segment. Outside the cylinder core,
// the closest point on that segment gives both the separating normal and the two
// witnesses. Squared distance to a convex solid has a monotone line derivative.
static bool capsuleCylinder(const ArmColliderPose& cap, const MRShapeGPU& sc, const ArmColliderPose& cyl,
                            const MRShapeGPU& sy, V3& point, V3& normal, double& separation) {
    const double height = sy.dimensions.y, radius = sy.dimensions.x;
    const auto gapAt = [&](double t) {
        const V3 relative = cap.center + cap.axis * t - cyl.center;
        const double axial = simd_dot(relative, cyl.axis);
        const V3 radial = relative - cyl.axis * axial;
        const double radiusSquared = simd_length_squared(radial);
        V3 gap = cyl.axis * (axial - std::clamp(axial, -height, height));
        if (radiusSquared > radius * radius)
            gap += radial * (1 - radius / std::sqrt(radiusSquared));
        return gap;
    };
    double lo = -sc.dimensions.y, hi = sc.dimensions.y, parameter = lo;
    V3 gap = gapAt(lo);
    if (simd_dot(gap, cap.axis) < 0) {
        parameter = hi;
        gap = gapAt(hi);
        if (simd_dot(gap, cap.axis) > 0) {
            for (unsigned i = 0; i < 46; ++i) {
                parameter = 0.5 * (lo + hi);
                gap = gapAt(parameter);
                if (simd_dot(gap, cap.axis) > 0)
                    hi = parameter;
                else
                    lo = parameter;
            }
        }
    }
    const double distance = simd_length(gap);
    if (distance < 1e-10)
        return false;
    normal = -gap / distance;
    separation = distance - sc.dimensions.x;
    point = cap.center + cap.axis * parameter + normal * (sc.dimensions.x + 0.5 * separation);
    return true;
}
struct ArmConstraintRow {
    std::array<double, 6> jacobian;
    double target, inverseResistance, force;
    bool active;
};
static double rowProduct(const std::array<double, 6>& a, const std::array<double, 6>& b) {
    double value = 0;
    for (int i = 0; i < 6; ++i)
        value += a[i] * b[i];
    return value;
}
static double referenceImpedance(double separation) {
    const double x = std::clamp(-separation * 1000.0, 0.0, 1.0);
    return 0.9 + 0.05 * (x < 0.5 ? 2 * x * x : 1 - 2 * (1 - x) * (1 - x));
}
static mr_float4 vector4(V3 value, double w = 0) {
    return {float(value.x), float(value.y), float(value.z), float(w)};
}
} // namespace

MRStepStatusCode SerialArmTask::contactStep(ArmState& s, const JointVector& target, double dt, Sample* sample,
                                            unsigned long long& previousActive) const {
    double mass[N][N]{};
    Kinematics k;
    JointVector bias, rhs, derivative, effort;
    dynamics(s.q.data(), s.v.data(), mass, bias.data(), &k);
    for (int j = 0; j < N; ++j) {
        const double raw = stiffness[j] * (target[j] - s.q[j]) - damping[j] * s.v[j];
        effort[j] = std::clamp(raw, -effortLimit[j], effortLimit[j]);
        derivative[j] = std::abs(raw) < effortLimit[j] ? dt * damping[j] : 0;
        rhs[j] = effort[j] - bias[j];
    }
    if (sample) {
        sample->contacts.clear();
        sample->effort = effort;
    }
    ArmColliderPose pose[maxShapes];
    for (unsigned i = 0; i < shapeCount; ++i) {
        const auto& g = geometry[i];
        auto& p = pose[i];
        if (g.link < 0) {
            p.center = g.center;
            p.axis = g.axis;
            continue;
        }
        p.center = k.origin[g.link] + simd_mul(k.orientation[g.link], g.center);
        p.axis = simd_mul(k.orientation[g.link], g.axis);
        p.extents = simd_abs(p.axis) * double(g.shape.dimensions.y) + double(g.shape.dimensions.x);
    }
    // Reserve four rays per contact. Cooked shape count limits the scratch space.
    ArmConstraintRow rows[262];
    unsigned count = 0, contacts = 0;
    const auto addPoint = [&](const Pair& pair, V3 point, V3 n, V3 tangent, double separation) {
        if (count + 4 > 256)
            return false;
        const auto& a = geometry[pair.a];
        const auto& b = geometry[pair.b];
        const double tau = 0.95 * std::max(pair.time, 2 * dt), impedance = referenceImpedance(separation);
        const double spring = -impedance * separation / (tau * tau);
        const double resistance = std::max(1e-15, (1 - impedance) * pair.weight / impedance);
        const double inverse =
            1.0 / (resistance * 2 * pair.friction * pair.friction * (1 + pair.friction * pair.friction));
        const V3 transverse = simd_cross(n, tangent);
        JointVector jn{}, ju{}, jv{};
        for (int j = 0; j < N; ++j) {
            const int sign = int(j <= b.link) - int(j <= a.link);
            if (!sign)
                continue;
            const V3 velocity = double(sign) * simd_cross(k.axis[j], point - k.origin[j]);
            jn[j] = simd_dot(n, velocity);
            ju[j] = pair.friction * simd_dot(tangent, velocity);
            jv[j] = pair.friction * simd_dot(transverse, velocity);
        }
        for (int edge = 0; edge < 4; ++edge) {
            auto& row = rows[count++];
            const auto& jt = edge < 2 ? ju : jv;
            for (int j = 0; j < N; ++j)
                row.jacobian[j] = jn[j] + (edge % 2 ? -jt[j] : jt[j]);
            row.target = spring - 2 / tau * rowProduct(row.jacobian, s.v);
            row.inverseResistance = inverse;
        }
        if (sample) {
            MRContactConstraintGPU c{};
            c.bodyA = a.shape.bodyIndex;
            c.bodyB = b.shape.bodyIndex;
            c.normal = vector4(n);
            c.tangent = vector4(tangent);
            c.pointAndSeparation = vector4(point, separation);
            c.friction.x = c.friction.y = pair.friction;
            sample->contacts.push_back(c);
        }
        ++contacts;
        return true;
    };
    const auto tangentFor = [](V3 normal, V3 preferred) {
        V3 t = preferred - normal * simd_dot(normal, preferred);
        if (simd_length_squared(t) < 1.e-12) {
            const V3 axis = std::abs(normal.y) < 0.5 ? V3{0, 1, 0} : V3{0, 0, 1};
            t = axis - normal * simd_dot(normal, axis);
        }
        return simd_normalize(t);
    };
    for (const auto& pair : pairs) {
        const auto& a = geometry[pair.a];
        const auto& b = geometry[pair.b];
        const auto& pa = pose[pair.a];
        const auto& pb = pose[pair.b];
        if (a.link < 0) {
            const V3 n = pa.axis;
            const double height = simd_dot(n, pb.center - pa.center);
            const double radius = b.shape.dimensions.x, half = b.shape.dimensions.y,
                         projection = simd_dot(n, pb.axis);
            if (height > std::abs(projection) * half + radius)
                continue;
            const bool capsule = b.shape.shapeType == MR_SHAPE_CAPSULE;
            const V3 tangent = tangentFor(n, capsule ? pb.axis : V3{});
            const auto surface = [&](V3 delta) {
                const double separation = height + simd_dot(n, delta);
                return separation > 0 ||
                       addPoint(pair, pb.center + delta - n * (0.5 * separation), n, tangent, separation);
            };
            if (capsule) {
                if (!surface(pb.axis * half - n * radius) || !surface(-pb.axis * half - n * radius))
                    return MR_STEP_CONTACT_CAPACITY_OVERFLOW;
            } else {
                const V3 nearCap = pb.axis * (projection > 0 ? -half : half);
                const V3 toward = pb.axis * projection - n;
                const V3 rim = radius * (simd_length_squared(toward) > 1e-28
                                             ? simd_normalize(toward)
                                             : simd_mul(k.orientation[b.link], b.radial));
                if (!surface(nearCap + rim) || !surface(-nearCap + rim))
                    return MR_STEP_CONTACT_CAPACITY_OVERFLOW;
                if (height + simd_dot(n, nearCap - 0.5 * rim) <= 0) {
                    const V3 side = simd_normalize(simd_cross(rim, pb.axis)) * (0.86602540378443865 * radius);
                    if (!surface(nearCap - 0.5 * rim + side) || !surface(nearCap - 0.5 * rim - side))
                        return MR_STEP_CONTACT_CAPACITY_OVERFLOW;
                }
            }
        } else {
            if (simd_any(simd_abs(pa.center - pb.center) > pa.extents + pb.extents))
                continue;
            // Narrow the box overlap with a separating direction on the two centerline segments.
            const V3 delta = pb.center - pa.center;
            const double ha = a.shape.dimensions.y, hb = b.shape.dimensions.y;
            const double ab = simd_dot(pa.axis, pb.axis), ad = simd_dot(pa.axis, delta),
                         bd = simd_dot(pb.axis, delta);
            const double orthogonal = std::max(0., 1 - ab * ab);
            double along = orthogonal > 1e-12 ? std::clamp((ad - ab * bd) / orthogonal, -ha, ha) : 0;
            const double other = std::clamp(ab * along - bd, -hb, hb);
            along = std::clamp(ad + ab * other, -ha, ha);
            const V3 gap = delta + pb.axis * other - pa.axis * along;
            const double radii = a.shape.dimensions.x + b.shape.dimensions.x;
            if (simd_length_squared(gap) > radii * radii && simd_dot(gap, delta) -
                                                                    std::abs(simd_dot(gap, pa.axis)) * ha -
                                                                    std::abs(simd_dot(gap, pb.axis)) * hb >
                                                                radii * simd_length(gap))
                continue;
            if (a.shape.shapeType == MR_SHAPE_CYLINDER || b.shape.shapeType == MR_SHAPE_CYLINDER) {
                V3 point, normal;
                double separation;
                bool resolved = false;
                if (a.shape.shapeType == MR_SHAPE_CAPSULE) {
                    resolved = capsuleCylinder(pa, a.shape, pb, b.shape, point, normal, separation);
                } else if (b.shape.shapeType == MR_SHAPE_CAPSULE) {
                    resolved = capsuleCylinder(pb, b.shape, pa, a.shape, point, normal, separation);
                    if (resolved)
                        normal = -normal;
                }
                if (!resolved) {
                    const auto result = intersectRound(pa, a.shape, pb, b.shape, point, normal, separation);
                    if (result != MR_STEP_SUCCESS)
                        return result;
                }
                if (separation <= 0 && !addPoint(pair, point, normal, tangentFor(normal, {}), separation))
                    return MR_STEP_CONTACT_CAPACITY_OVERFLOW;
                continue;
            }
            MRShapeGPU shapes[2] = {a.shape, b.shape};
            MRBodyStateGPU bodies[2]{};
            for (int j = 0; j < 2; ++j) {
                const int link = (j == 0 ? a : b).link;
                shapes[j].bodyIndex = j;
                bodies[j].flagsAndIndices[0] = MR_MOTION_DYNAMIC;
                bodies[j].position = vector4(k.origin[link] + simd_mul(k.orientation[link], links[link].com));
                auto quat = simd_quaternion(k.orientation[link]).vector;
                bodies[j].orientation = {float(quat.x), float(quat.y), float(quat.z), float(quat.w)};
            }
            PersistentManifoldCache cache;
            auto frame = collideCpuReference(shapes, bodies, {.capacities = {1, 16, 1}}, cache);
            if (!frame.succeeded())
                return frame.diagnostics.code;
            for (const auto& c : frame.rawContacts) {
                const double separation = c.normalAndSeparation.w;
                if (separation > 0)
                    continue;
                const V3 n = xyz(c.normalAndSeparation);
                if (!addPoint(pair, 0.5 * (xyz(c.pointAWorld) + xyz(c.pointBWorld)), n, tangentFor(n, {}),
                              separation))
                    return MR_STEP_CONTACT_CAPACITY_OVERFLOW;
            }
        }
    }
    for (int i = 0; i < N; ++i) {
        const double separation = std::min(s.q[i] - limit[i][0], limit[i][1] - s.q[i]);
        if (separation >= 0)
            continue;
        const double sign = s.q[i] < limit[i][0] ? 1 : -1, imp = referenceImpedance(separation),
                     tau = 0.95 * std::max(0.02, 2 * dt);
        auto& row = rows[count++];
        row.jacobian = {};
        row.jacobian[i] = sign;
        row.target = -imp * separation / (tau * tau) - 2 / tau * sign * s.v[i];
        row.inverseResistance = imp / ((1 - imp) * weights[i]);
    }
    if (count) {
        for (unsigned i = 0; i < count; ++i)
            rows[i].active = i < 64 && (previousActive & (1ull << i));
        JointVector priorAcceleration{};
        for (unsigned iteration = 0;; ++iteration) {
            double work[N][N];
            std::memcpy(work, mass, sizeof(work));
            auto load = rhs;
            for (unsigned i = 0; i < count; ++i) {
                auto& row = rows[i];
                if (!row.active)
                    continue;
                for (int j = 0; j < N; ++j) {
                    double gain = row.inverseResistance * row.jacobian[j];
                    load[j] += gain * row.target;
                    for (int k = 0; k <= j; ++k)
                        work[j][k] += gain * row.jacobian[k];
                }
            }
            auto acc = solve(work, load);
            // Globalize Newton when a change of active rays crosses several kinks.
            // The directional derivative of this compliant contact energy is monotone.
            bool shortened = false;
            if (iteration >= 3) {
                JointVector direction{};
                double slope = 0, curvature = 0;
                for (int i = 0; i < N; ++i)
                    direction[i] = acc[i] - priorAcceleration[i];
                for (int i = 0; i < N; ++i) {
                    double md = 0, ma = 0;
                    for (int j = 0; j < N; ++j) {
                        const double mij = mass[std::max(i, j)][std::min(i, j)];
                        md += mij * direction[j];
                        ma += mij * priorAcceleration[j];
                    }
                    slope += direction[i] * (ma - rhs[i]);
                    curvature += direction[i] * md;
                }
                const auto derivativeAt = [&](double fraction) {
                    double value = slope + fraction * curvature;
                    for (unsigned i = 0; i < count; ++i) {
                        const auto& row = rows[i];
                        const double jd = rowProduct(row.jacobian, direction);
                        const double gap =
                            row.target - rowProduct(row.jacobian, priorAcceleration) - fraction * jd;
                        value -= row.inverseResistance * jd * std::max(0., gap);
                    }
                    return value;
                };
                if (derivativeAt(1) > 0) {
                    double low = 0, high = 1;
                    for (unsigned j = 0; j < 36; ++j) {
                        const double middle = 0.5 * (low + high);
                        if (derivativeAt(middle) < 0)
                            low = middle;
                        else
                            high = middle;
                    }
                    shortened = high < 1 - 1e-8;
                    for (int i = 0; i < N; ++i)
                        acc[i] = priorAcceleration[i] + high * direction[i];
                }
            }
            priorAcceleration = acc;
            bool changed = false;
            for (unsigned i = 0; i < count; ++i) {
                auto& row = rows[i];
                row.force = row.inverseResistance * (row.target - rowProduct(row.jacobian, acc));
                bool active = row.force > 0;
                changed |= active != row.active;
                row.active = active;
            }
            if (!changed && !shortened)
                break;
            if (iteration >= 40)
                return MR_STEP_DID_NOT_CONVERGE;
        }
        previousActive = 0;
        for (unsigned i = 0; i < count; ++i) {
            const auto& row = rows[i];
            if (!row.active)
                continue;
            if (i < 64)
                previousActive |= 1ull << i;
            for (int j = 0; j < N; ++j)
                rhs[j] += row.jacobian[j] * row.force;
        }
        if (sample)
            for (unsigned c = 0; c < contacts; ++c) {
                auto& contact = sample->contacts[c];
                double f[4];
                for (int j = 0; j < 4; ++j)
                    f[j] = std::max(0., rows[4 * c + j].force);
                contact.impulses = {float(dt * (f[0] + f[1] + f[2] + f[3])),
                                    float(dt * contact.friction.x * (f[0] - f[1])),
                                    float(dt * contact.friction.x * (f[2] - f[3])), 0};
            }
    } else
        previousActive = 0;
    for (int j = 0; j < N; ++j)
        mass[j][j] += derivative[j];
    const auto acc = solve(mass, rhs);
    for (int j = 0; j < N; ++j) {
        s.v[j] += dt * acc[j];
        s.q[j] += dt * s.v[j];
        if (!std::isfinite(s.q[j]) || std::abs(s.q[j]) > std::numeric_limits<float>::max() ||
            std::abs(s.v[j]) > std::numeric_limits<float>::max())
            return MR_STEP_NONFINITE_RESULT;
    }
    return MR_STEP_SUCCESS;
}

} // namespace metalrobo
