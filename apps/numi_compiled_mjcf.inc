// Resolved MJCF to native mechanics. The URDF DOM produced here is used only
// by the presentation cooker. The simulation executable never loads MuJoCo.
bool hasServo(const xmlNode *parent) {
    for (auto *n = parent->children; n; n = n->next) {
        if (n->type == XML_ELEMENT_NODE && (tag(n) == "general" || tag(n) == "position"))
            return true;
    }
    return false;
}

struct ModelFiles {
    mjVFS vfs{};
    ModelFiles() { mj_defaultVFS(&vfs); }
    ~ModelFiles() { mj_deleteVFS(&vfs); }
};

void stageMeshFiles(xmlNode *node, const std::filesystem::path &folder, const std::filesystem::path &meshdir,
                    MJCFImport &result, ModelFiles &files) {
    for (; node; node = node->next) {
        if (node->type != XML_ELEMENT_NODE)
            continue;
        if (tag(node) == "extension" || tag(node) == "plugin" || tag(node) == "attach" ||
            tag(node) == "composite" || tag(node) == "flexcomp" || tag(node) == "include" ||
            property(node, "assetdir") || property(node, "texturedir") || property(node, "content_type")) {
            invalid(node, "Unsupported external or generated MJCF resource.");
        }
        if (auto file = property(node, "file")) {
            if (tag(node) != "mesh" || !node->parent || tag(node->parent) != "asset") {
                invalid(node, "Only local mesh assets are supported.");
            }
            auto source = localFile(node, folder, meshdir / *file);
            const std::string ext = source.extension().string();
            if (ext != ".obj" && ext != ".stl")
                invalid(node, "Use OBJ or STL meshes.");
            if (!property(node, "name"))
                xmlSetProp(node, BAD_CAST "name", BAD_CAST source.stem().c_str());
            std::string key = "asset_" + std::to_string(result.meshes.size()) + ext;
            auto size = std::filesystem::file_size(source);
            if (size == 0 || size > 128 * 1024 * 1024)
                invalid(node, "Invalid mesh file size.");
            std::vector<char> bytes(size);
            std::ifstream stream(source, std::ios::binary);
            if (!stream.read(bytes.data(), bytes.size()) ||
                mj_addBufferVFS(&files.vfs, key.c_str(), bytes.data(), int(size)) != 0) {
                invalid(node, "Could not stage the local mesh.");
            }
            xmlSetProp(node, BAD_CAST "file", BAD_CAST key.c_str());
            result.meshes.push_back({node, source});
        }
        stageMeshFiles(node->children, folder, meshdir, result, files);
    }
}

template <size_t N> std::array<double, N> mjValues(const mjtNum *a) {
    std::array<double, N> values;
    std::copy_n(a, N, values.begin());
    return values;
}
mr_float4 vector4(const Vec3 &a, double w = 0) { return {float(a[0]), float(a[1]), float(a[2]), float(w)}; }
mr_float4 engineQuat(const Quat &a) { return {float(a[1]), float(a[2]), float(a[3]), float(a[0])}; }
Quat product(Quat a, Quat b) {
    Quat c;
    mju_mulQuat(c.data(), a.data(), b.data());
    return c;
}

void addPrimitiveVisual(xmlNode *link, int kind, const Vec3 &position, const Quat &orientation,
                        const Vec3 &size, const float *rgba, const std::string &materialName) {
    auto add = [&](int shape, const Vec3 &offset) {
        auto *visual = append(link, "visual");
        origin(visual, sum(position, rotate(orientation, offset)), orientation);
        auto *geometry = append(visual, "geometry");
        if (shape == mjGEOM_BOX) {
            append(geometry, "box", {{"size", numberList(Vec3{2 * size[0], 2 * size[1], 2 * size[2]})}});
        } else if (shape == mjGEOM_SPHERE) {
            append(geometry, "sphere", {{"radius", numberList(std::array{size[0]})}});
        } else {
            append(geometry, "cylinder",
                   {{"radius", numberList(std::array{size[0]})},
                    {"length", numberList(std::array{2 * size[1]})}});
        }
        auto *material = append(visual, "material", {{"name", materialName}});
        append(material, "color", {{"rgba", numberList(std::array{rgba[0], rgba[1], rgba[2], rgba[3]})}});
    };
    add(kind, {});
    if (kind == mjGEOM_CAPSULE) {
        add(mjGEOM_SPHERE, {0, 0, -size[1]});
        add(mjGEOM_SPHERE, {0, 0, size[1]});
    }
}

void compileNativeMJCF(MJCFImport &result, const std::filesystem::path &source) {
    auto *root = xmlDocGetRootElement(result.model.get());
    auto *compiler = const_cast<xmlNode *>(single(root, "compiler"));
    const std::filesystem::path meshdir = compiler ? property(compiler, "meshdir").value_or("") : "";
    if (compiler)
        xmlUnsetProp(compiler, BAD_CAST "meshdir");
    ModelFiles files;
    stageMeshFiles(root, source.parent_path(), meshdir, result, files);
    xmlChar *text = nullptr;
    int length = 0;
    xmlDocDumpMemory(result.model.get(), &text, &length);
    if (!text)
        throw std::bad_alloc{};
    const int added = mj_addBufferVFS(&files.vfs, "numi-input.xml", text, length);
    xmlFree(text);
    if (added)
        throw std::runtime_error("Could not stage MJCF.");
    char error[2048]{};
    std::unique_ptr<mjModel, decltype(&mj_deleteModel)> compiled(
        mj_loadXML("numi-input.xml", &files.vfs, error, sizeof(error)), mj_deleteModel);
    if (!compiled)
        throw std::runtime_error(std::string("MJCF compilation failed: ") + error);
    const mjModel &m = *compiled;
    auto require = [](bool condition, const std::string &reason) {
        if (!condition)
            throw std::runtime_error("Native MJCF import: " + reason);
    };
    auto name = [&](mjtObj type, int index, const char *prefix) {
        const char *n = mj_id2name(&m, type, index);
        return n ? std::string(n) : std::string(prefix) + std::to_string(index);
    };
    require(m.ntendon == 0 && m.neq == 0,
            "tendon and loop-closure dynamics require native constraint support.");
    for (int g = 0; g < m.ngeom; ++g) {
        require(m.geom_condim[g] <= 3 || (m.geom_contype[g] == 0 && m.geom_conaffinity[g] == 0),
                "geom " + name(mjOBJ_GEOM, g, "geom_") + " requires torsional or rolling contact friction.");
    }
    require(m.nbody < 4096 && m.ngeom < 4096 && m.nq == m.nv && m.nv == m.nu && m.nu > 0 && m.njnt == m.nu &&
                m.nkey <= 1 && m.nsensor == 0 && m.npair == 0 && m.nexclude == 0 && m.nmocap == 0 &&
                m.nflex == 0 && m.nplugin == 0 && m.na == 0,
            "this native servo path requires one fixed-base scalar joint per actuator, without extra "
            "constraints.");
    require(m.opt.gravity[0] == 0 && m.opt.gravity[1] == 0 && m.opt.gravity[2] <= 0 &&
                m.opt.gravity[2] >= -100 && m.opt.viscosity == 0 && m.opt.density == 0 &&
                m.opt.integrator == mjINT_IMPLICITFAST && m.opt.impratio == 1 &&
                m.opt.cone == mjCONE_PYRAMIDAL && !m.opt.disableflags && !m.opt.enableflags &&
                m.opt.wind[0] == 0 && m.opt.wind[1] == 0 && m.opt.wind[2] == 0,
            "unsupported gravity, fluid or integrator settings.");
    const double rate = .02 / m.opt.timestep;
    require(rate >= 1 && rate <= 100 && std::abs(rate - std::round(rate)) < 1e-7,
            "timestep must divide 20 ms.");
    result.physicsSubsteps = unsigned(std::round(rate));
    result.gravity = float(-m.opt.gravity[2]);
    auto &model = result.mechanics.emplace();
    model.name = property(root, "model").value_or("MJCF model");
    auto &w = model.world;
    w.abiVersion = MR_ENGINE_ABI_VERSION;
    w.articulationCount = 1;
    w.bodyCount = m.nbody;
    w.jointCount = m.nbody - 1;
    w.nq = m.nq;
    w.nv = m.nv;
    w.solverType = MR_SOLVER_TEMPORAL_CONE;
    w.frictionConeType = MR_FRICTION_CONE_PYRAMID_4;
    w.gravityAndTimestep = {0, 0, -result.gravity, float(m.opt.timestep)};
    w.solverScales = {1e-6f, 1e-9f, 2, 1e-4f};
    MRArticulationGPU art{};
    art.rootType = MR_ROOT_FIXED;
    art.bodyCount = w.bodyCount;
    art.jointCount = w.jointCount;
    art.nq = w.nq;
    art.nv = w.nv;
    model.articulations.push_back(art);
    // Existing saved studies recook their source and replay from the compiled reference.
    // Use the authored home only when the reference violates the imported joint limits.
    const mjtNum *initialQ = m.qpos0;
    for (int j = 0; m.nkey && j < m.njnt; ++j) {
        const double q = m.qpos0[m.jnt_qposadr[j]];
        if (m.jnt_limited[j] && (q < m.jnt_range[2 * j] || q > m.jnt_range[2 * j + 1])) {
            initialQ = m.key_qpos;
            break;
        }
    }
    model.defaultQ.assign(initialQ, initialQ + m.nq);
    model.defaultV.assign(m.nv, 0);
    result.urdf.reset(xmlNewDoc(BAD_CAST "1.0"));
    auto *robot = xmlNewNode(nullptr, BAD_CAST "robot");
    if (!robot || !result.urdf)
        throw std::bad_alloc{};
    xmlDocSetRootElement(result.urdf.get(), robot);
    xmlSetProp(robot, BAD_CAST "name", BAD_CAST model.name.c_str());
    std::vector<xmlNode *> links;
    for (int b = 0; b < m.nbody; ++b) {
        model.bodyNames.push_back(name(mjOBJ_BODY, b, "body_"));
        links.push_back(append(robot, "link", {{"name", model.bodyNames.back()}}));
        require(m.body_jntnum[b] <= 1 && m.body_gravcomp[b] == 0,
                "unsupported joint stack or gravity compensation.");
        const auto center = mjValues<3>(m.body_ipos + 3 * b);
        MRBodyPropertiesGPU body{};
        body.parentBody = b ? m.body_parentid[b] : MR_INVALID_INDEX;
        body.inboundJoint = b ? b - 1 : MR_INVALID_INDEX;
        body.motionType = MR_MOTION_DYNAMIC;
        double mass = b ? m.body_mass[b] : 1.0;
        require(mass > 0, "massless moving or welded links require inertia merging.");
        body.massAndInverseMass = {float(mass), float(1 / mass), 0, 0};
        body.centerOfMass = vector4(center);
        mjtNum R[9];
        mju_quat2Mat(R, m.body_iquat + 4 * b);
        mr_float4 inertiaRows[3], inverseRows[3];
        for (int r = 0; r < 3; ++r) {
            Vec3 row{}, inv{};
            for (int c = 0; c < 3; ++c)
                for (int k = 0; k < 3; ++k) {
                    double I = b ? m.body_inertia[3 * b + k] : 1.0;
                    require(I > 0, "invalid principal inertia.");
                    row[c] += R[3 * r + k] * I * R[3 * c + k];
                    inv[c] += R[3 * r + k] / I * R[3 * c + k];
                }
            inertiaRows[r] = vector4(row);
            inverseRows[r] = vector4(inv);
        }
        body.inertiaRow0 = inertiaRows[0];
        body.inertiaRow1 = inertiaRows[1];
        body.inertiaRow2 = inertiaRows[2];
        body.inverseInertiaRow0 = inverseRows[0];
        body.inverseInertiaRow1 = inverseRows[1];
        body.inverseInertiaRow2 = inverseRows[2];
        body.dampingAndSpeedLimits = {0, 0, 1e6f, 1e6f};
        model.bodies.push_back(body);
        if (!b)
            continue;
        int parent = m.body_parentid[b], j = m.body_jntnum[b] ? m.body_jntadr[b] : -1;
        auto rotation = mjValues<4>(m.body_quat + 4 * b);
        Vec3 pivot = j >= 0 ? mjValues<3>(m.jnt_pos + 3 * j) : Vec3{};
        MRJointDescriptorGPU joint{};
        joint.parentBody = parent;
        joint.childBody = b;
        joint.jointType = MR_JOINT_FIXED;
        joint.parentAnchor = vector4(difference(sum(mjValues<3>(m.body_pos + 3 * b), rotate(rotation, pivot)),
                                                mjValues<3>(m.body_ipos + 3 * parent)));
        joint.childAnchor = vector4(difference(pivot, center));
        joint.parentRotation = engineQuat(rotation);
        joint.childRotation = {0, 0, 0, 1};
        joint.qOffset = joint.vOffset = unsigned(model.dofs.size());
        std::string jointName = j >= 0 ? name(mjOBJ_JOINT, j, "joint_") : "numi_weld_" + std::to_string(b);
        if (j >= 0) {
            require((m.jnt_type[j] == mjJNT_HINGE || m.jnt_type[j] == mjJNT_SLIDE) &&
                        m.jnt_dofadr[j] == int(model.dofs.size()) && m.qpos0[m.jnt_qposadr[j]] == 0 &&
                        m.jnt_stiffness[j] == 0 && m.dof_frictionloss[m.jnt_dofadr[j]] == 0 &&
                        m.dof_damping[m.jnt_dofadr[j]] == 0 && !m.jnt_actfrclimited[j],
                    "unsupported joint reference, passive law, order or actuator clamp on " + jointName);
            joint.jointType = m.jnt_type[j] == mjJNT_HINGE ? MR_JOINT_REVOLUTE : MR_JOINT_PRISMATIC;
            joint.nq = joint.nv = 1;
            joint.axis0 = vector4(mjValues<3>(m.jnt_axis + 3 * j));
            MRDofPropertiesGPU dof{};
            dof.jointIndex = b - 1;
            dof.qIndex = joint.qOffset;
            dof.vIndex = joint.vOffset;
            dof.flags = MR_DOF_FLAG_ACTUATED | MR_DOF_FLAG_DRIVE | MR_DOF_FLAG_EFFORT_LIMIT |
                        MR_DOF_FLAG_AFFINE_SERVO;
            require(m.jnt_limited[j], "servo joints require bounded travel.");
            dof.flags |= MR_DOF_FLAG_POSITION_LIMIT;
            dof.limits = {float(m.jnt_range[2 * j]), float(m.jnt_range[2 * j + 1]), 0, 0};
            dof.drive.z = float(m.dof_armature[dof.vIndex]);
            model.dofs.push_back(dof);
            model.dofNames.push_back(jointName);
        }
        model.joints.push_back(joint);
        model.jointNames.push_back(jointName);
    }
    std::set<int> controlled;
    for (int a = 0; a < m.nu; ++a) {
        int j = m.actuator_trnid[2 * a];
        auto *gain = m.actuator_gainprm + mjNGAIN * a;
        auto *bias = m.actuator_biasprm + mjNBIAS * a;
        require(m.actuator_trntype[a] == mjTRN_JOINT && j >= 0 && j < m.njnt && controlled.insert(j).second &&
                    m.actuator_dyntype[a] == mjDYN_NONE && m.actuator_gaintype[a] == mjGAIN_FIXED &&
                    m.actuator_biastype[a] == mjBIAS_AFFINE && gain[0] > 0 && bias[0] == 0 &&
                    gain[0] == -bias[1] && bias[2] <= 0 && m.actuator_gear[6 * a] == 1 &&
                    m.actuator_ctrllimited[a] && m.actuator_forcelimited[a] &&
                    m.actuator_ctrlrange[2 * a] == -m.actuator_ctrlrange[2 * a + 1] &&
                    m.actuator_forcerange[2 * a] == -m.actuator_forcerange[2 * a + 1],
                "unsupported actuator transmission, range or servo law on " +
                    name(mjOBJ_ACTUATOR, a, "actuator_"));
        auto &dof = model.dofs.at(m.jnt_dofadr[j]);
        dof.limits.w = float(m.actuator_forcerange[2 * a + 1]);
        dof.drive.x = float(gain[0]);
        dof.drive.y = float(-bias[2]);
        require(!m.nkey || m.key_qvel[dof.vIndex] == 0,
                "nonzero keyframe velocities require native reset support.");
        result.motors.push_back({name(mjOBJ_ACTUATOR, a, "actuator_"), model.dofNames[dof.vIndex],
                                 dof.limits.w, m.actuator_ctrlrange[2 * a + 1], gain[0], -bias[2],
                                 m.nkey ? m.key_qpos[dof.qIndex] : 0, m.nkey ? m.key_ctrl[a] : 0});
    }
    const Quat yToZ{std::sqrt(.5), std::sqrt(.5), 0, 0};
    for (int g = 0; g < m.ngeom; ++g) {
        const int b = m.geom_bodyid[g], type = m.geom_type[g];
        const auto pos = mjValues<3>(m.geom_pos + 3 * g);
        auto quat = mjValues<4>(m.geom_quat + 4 * g);
        auto id = name(mjOBJ_GEOM, g, "geom_");
        if (type == mjGEOM_MESH && m.geom_contype[g] == 0 && m.geom_conaffinity[g] == 0) {
            int mesh = m.geom_dataid[g];
            auto meshName = name(mjOBJ_MESH, mesh, "mesh_");
            auto found = std::ranges::find_if(result.meshes, [&](const MJCFMesh &entry) {
                return property(entry.element, "name") == meshName;
            });
            require(found != result.meshes.end(), "mesh source missing for " + meshName);
            auto meshRotation = mjValues<4>(m.mesh_quat + 4 * mesh);
            for (int k = 1; k < 4; ++k)
                meshRotation[k] = -meshRotation[k];
            const auto authored = product(quat, meshRotation);
            auto *visual = append(links[b], "visual");
            origin(visual, difference(pos, rotate(authored, mjValues<3>(m.mesh_pos + 3 * mesh))), authored);
            auto *geo = append(visual, "geometry");
            append(geo, "mesh",
                   {{"filename", found->path.lexically_relative(source.parent_path()).string()},
                    {"scale", numberList(mjValues<3>(m.mesh_scale + 3 * mesh))}});
            const float *color =
                m.geom_matid[g] >= 0 ? m.mat_rgba + 4 * m.geom_matid[g] : m.geom_rgba + 4 * g;
            auto *material = append(visual, "material", {{"name", "mjcf_color_" + std::to_string(g)}});
            append(material, "color",
                   {{"rgba", numberList(std::array{color[0], color[1], color[2], color[3]})}});
            continue;
        }
        const bool primitive =
            type == mjGEOM_BOX || type == mjGEOM_SPHERE || type == mjGEOM_CYLINDER || type == mjGEOM_CAPSULE;
        if (primitive && m.geom_group[g] <= 2) {
            const float *color =
                m.geom_matid[g] >= 0 ? m.mat_rgba + 4 * m.geom_matid[g] : m.geom_rgba + 4 * g;
            addPrimitiveVisual(links[b], type, pos, quat, mjValues<3>(m.geom_size + 3 * g), color,
                               "mjcf_color_" + std::to_string(g));
        }
        if (primitive && m.geom_contype[g] == 0 && m.geom_conaffinity[g] == 0)
            continue;
        require(m.geom_contype[g] == 1 && m.geom_conaffinity[g] == 1 && m.geom_condim[g] == 3,
                "unsupported collision masks or contact dimension on " + id);
        const auto imp = mjValues<5>(m.geom_solimp + 5 * g);
        require(imp == std::array{.9, .95, .001, .5, 2.} && m.geom_solref[2 * g] > 0 &&
                    m.geom_solref[2 * g + 1] == 1 && m.geom_priority[g] == 0 && m.geom_solmix[g] == 1 &&
                    m.geom_margin[g] == 0 && m.geom_gap[g] == 0,
                "unsupported contact impedance, damping ratio, mixing or margin on " + id);
        MRMaterialGPU material{};
        material.friction = {float(m.geom_friction[3 * g]), float(m.geom_friction[3 * g]), 0, 0};
        material.response = {0, .5f, 0, 0};
        material.geometry = {0, 0, float(m.body_invweight0[2 * b]), float(m.geom_solref[2 * g])};
        if (type == mjGEOM_PLANE) {
            require(!b && !result.ground && pos == Vec3{} && rotate(quat, {0, 0, 1}) == Vec3{0, 0, 1},
                    "only a horizontal world floor at zero is supported.");
            result.floorMaterial = material;
            result.ground = true;
            continue;
        }
        require(b && (type == mjGEOM_CAPSULE || type == mjGEOM_CYLINDER || type == mjGEOM_SPHERE ||
                      type == mjGEOM_BOX),
                "unsupported collision geometry on " + id);
        MRShapeGPU shape{};
        shape.bodyIndex = b;
        shape.collisionGroup = 1;
        shape.collisionMask = ~0u;
        shape.slotGeneration = unsigned(model.shapes.size() + 1);
        shape.localPosition = vector4(difference(pos, mjValues<3>(m.body_ipos + 3 * b)));
        bool axial = type == mjGEOM_CAPSULE || type == mjGEOM_CYLINDER;
        shape.localRotation = engineQuat(axial ? product(quat, yToZ) : quat);
        const auto size = mjValues<3>(m.geom_size + 3 * g);
        shape.shapeType = type == mjGEOM_CAPSULE    ? MR_SHAPE_CAPSULE
                          : type == mjGEOM_CYLINDER ? MR_SHAPE_CYLINDER
                          : type == mjGEOM_SPHERE   ? MR_SHAPE_SPHERE
                                                    : MR_SHAPE_BOX;
        shape.dimensions = vector4(size);
        shape.contactRestAndBoundingRadius = {
            float(m.geom_margin[g]), float(m.geom_margin[g] - m.geom_gap[g]), float(m.geom_rbound[g]), 0};
        shape.materialIndex = unsigned(model.materials.size());
        model.materials.push_back(material);
        model.shapes.push_back(shape);
        model.shapeNames.push_back(id);
    }
    if (model.materials.empty())
        model.materials.push_back({});
    w.materialCount = unsigned(model.materials.size());
    w.shapeCount = unsigned(model.shapes.size());
    w.pairCapacity = std::max(1u, w.shapeCount * (w.shapeCount ? w.shapeCount - 1 : 0) / 2);
    w.contactCapacity = std::max(8u, 4 * w.pairCapacity);
    w.constraintCapacity = w.contactCapacity + 2 * w.nv;
    w.islandCapacity = w.bodyCount;
    std::string reason;
    if (!model.valid(&reason))
        throw std::runtime_error("Native MJCF model: " + reason);
}
