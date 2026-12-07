static NSDictionary *readRecording(const fs::path &p) {
    if (fs::file_size(p) > 256u * 1024u * 1024u)
        throw std::runtime_error("Recording exceeds the supported size");
    auto data = [NSData dataWithContentsOfFile:@(p.c_str())];
    NSError *error = nil;
    id object = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&error] : nil;
    if (![object isKindOfClass:NSDictionary.class] ||
        (![object[@"format"] isEqual:@"numi.cloth.v1"] && ![object[@"format"] isEqual:@"numi.cloth.v2"]))
        throw std::runtime_error("Invalid cloth recording");
    return object;
}
static int replayPanda(char **argv) {
    fs::path root = argv[1], project = argv[2], input = argv[4], output = argv[5];
    // A replay produces a document. Preserve existing symlink targets and
    // leave directories, device nodes and other special files untouched.
    if (fs::is_symlink(fs::symlink_status(output))) output = fs::canonical(output);
    if (fs::exists(output) && !fs::is_regular_file(output))
        throw std::runtime_error("Choose a regular file as the replay destination");
    if (fs::exists(output) && fs::equivalent(input, output))
        throw std::runtime_error("Choose a separate replay destination");
    auto d = readRecording(input);
    NSArray *frames = d[@"frames"];
    unsigned sub = [d[@"controlSubsteps"] unsignedIntValue];
    NSString *key = d[@"scene"];
    const bool speedBased = [d[@"format"] isEqual:@"numi.cloth.v2"];
    if (speedBased ? (![d[@"frictionLaw"] isEqual:@"fixed-speed"] || [d[@"schemaRevision"] intValue] != 4)
                   : (d[@"frictionLaw"] != nil || [d[@"schemaRevision"] intValue] != 3))
        throw std::runtime_error("Unsupported recorded friction model");
    if (![key isKindOfClass:NSString.class] || ![key hasPrefix:@"panda-"] ||
        ![frames isKindOfClass:NSArray.class] || frames.count < 2 ||
        sub < 1 || sub > 32 || (frames.count - 1) % sub || frames.count > 57601)
        throw std::runtime_error("Recording has incomplete Panda control ticks");
    auto world = digestFile(project / "towel.worldpack"),
         shader = digestFile(root / "NeuralCloth/NumiNeuralCloth.metallib");
    auto rig = rigIdentity(root, project);
    const bool sameRuntime = [d[@"rigAssetsSHA256"] isEqual:@(rig.c_str())] &&
        [d[@"solverCodeSHA256"] isEqual:@NUMI_CLOTH_CODE_ID] && [d[@"shaderSHA256"] isEqual:@(shader.c_str())];
    // Verify each known older runtime against this project's assets. Replays
    // across versions must reproduce every saved physical frame before succeeding.
    auto matchesRuntime = [&](NSString *code, NSString *kernels, const char *adapter) {
        return [d[@"solverCodeSHA256"] isEqual:code] && [d[@"shaderSHA256"] isEqual:kernels] &&
               [d[@"rigAssetsSHA256"] isEqual:@(rigIdentity(root, project, adapter).c_str())];
    };
    const bool previousRuntime = !speedBased && !sameRuntime &&
        (matchesRuntime(@"8057586cc9a308e242979c36902b6b7d3ec6704a86c9f9efa99594d47c7cb173",
                        @"d997140a7a7e859e23370fd5a16950882cbb3ef83bfc23cee1d6bfc8197f3f8b",
                        "1169c9468de4a1b2bffed9761849d14bbf45d7108caa6e37cf374b3126872739") ||
         matchesRuntime(@"981be8ff790abfd5d522134800a2ed3bd30a736a326611c836b16b1b53d7bf6c",
                        @"35a0a1a75ae4947a61af0723d0eb8c8a013da8d979ffbe143d1cf718b3d879ec",
                        "f3349cd3afbce374362f5d3f0d93a5fc7d06a7d62c15d368f8a0ddd244aaa9e6") ||
         matchesRuntime(@"9a24aa74ca814ccf1999ac586d55ddf26c389f0724d865fdcdbb1f88bc410b60",
                        @"c991bcfe416df8d7044dfa1812542c6c76d28a5a8eade6409358b88d9b595a63",
                        "4a757b5c704a10be171312564c09dbdadaa35ab5413cdb54c5cda1c33558a962") ||
         matchesRuntime(@"5cd92689b3c47e09d1b034370c0c71ebcc76cd2769e71b8c17e84e11bd8d65da",
                        @"3f8ff36ede67ef46f6d17162b426574581cdb0ffcbca7a75736eb54965e32d6e",
                        "c038c206da207df1321b0d703c8f18baa911a7fd5f6779672c7068b45311b540") ||
         matchesRuntime(@"5cd92689b3c47e09d1b034370c0c71ebcc76cd2769e71b8c17e84e11bd8d65da",
                        @"3f8ff36ede67ef46f6d17162b426574581cdb0ffcbca7a75736eb54965e32d6e",
                        "0ca151ad3c3eef67e8ae754031c5bc052214d68c935d9a6da5249f69c2efc563") ||
         matchesRuntime(@"5cd92689b3c47e09d1b034370c0c71ebcc76cd2769e71b8c17e84e11bd8d65da",
                        @"3f8ff36ede67ef46f6d17162b426574581cdb0ffcbca7a75736eb54965e32d6e",
                        "6a8ff721f99ce6084dd73af62b3cf4c8d32ea7cf5d4e54486cce9e438e81c669") ||
         matchesRuntime(@"5cd92689b3c47e09d1b034370c0c71ebcc76cd2769e71b8c17e84e11bd8d65da",
                        @"3f8ff36ede67ef46f6d17162b426574581cdb0ffcbca7a75736eb54965e32d6e",
                        "1ebfe9241342f8a887864dd8a65d6bd6efd5847caab4701e87641f5464d24039") ||
         matchesRuntime(@"7081328a3800b82cc1768b4be39a65ae2d5ff9b459a71ee88a3bed9332185c4e",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "2f22d0c1898bfcbb7ac1ffd223b0565a1b17639676a13c7d96d93e557cd691ef") ||
         matchesRuntime(@"ffed2dc07ecd317a5e90ff888b59ac21bc71156577ee98af407ea8e334bab37a",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "21ad4a14536d31fb3443f1e6993ee26d15888651a89df80ffbd8ffa92f65717c") ||
         matchesRuntime(@"3045689f05e96a1b432e055057aa5d47c261d8f7eeb368cab5b8d3f25863f6cb",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "f526ebc0677c3c8cb451d795b1fa08661cbefe0ebc95809fedd703dfd767a4d0") ||
         matchesRuntime(@"3045689f05e96a1b432e055057aa5d47c261d8f7eeb368cab5b8d3f25863f6cb",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "120e39b173a22e84e14bddee3f31421ff90cfad5b180ad77fa3ed54c24b1b7c8") ||
         matchesRuntime(@"3045689f05e96a1b432e055057aa5d47c261d8f7eeb368cab5b8d3f25863f6cb",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "47f2a734ee304eba4bfd317cc0e0de7dae3260f659791b7048b36b5c349a30da") ||
         matchesRuntime(@"07800ba3bf7ab4413b2505e25a3734094bfce2fb2d4ca3037e97785fe448f04b",
                        @"1d522ce920c213b53855a0ba472300c2d4f708428236b2bd45087ab50ac6c21b",
                        "2a0df77c2b8d3c63792069e8b88c807867e511df23144b9e01678be9520ef47f") ||
         matchesRuntime(@"056d24b3f8b16e98663290aba162ce97b6a5ce9c58842620bc702625efa321b2",
                        @"7ea83869623e61f7dfa784b9898900a8c130c9913c1d1ad88f9e703d6d386a0a",
                        "51f4b114b6ad0a576d429d90bfad65cad024752879ae9a692afceec59847955b") ||
         matchesRuntime(@"f128e801c641e1f45730f0f7d420e7e480d0c571192f2c0e29be5ac3672a7f5e",
                        @"08dc89463c1f626b315171e3068fafa2d2b046fe382dafc38662e9b67c37e120",
                        "10cc5e6656712d33f8308ee13e6df2e8fd079abc5178d9997a17899705546d9c") ||
         matchesRuntime(@"f128e801c641e1f45730f0f7d420e7e480d0c571192f2c0e29be5ac3672a7f5e",
                        @"08dc89463c1f626b315171e3068fafa2d2b046fe382dafc38662e9b67c37e120",
                        "cfa4418a3ec2537157b0d2b2efd014e85e518d9cbbf67c454ade0490bf1912ea") ||
         matchesRuntime(@"84449bc80d091a39675e8558eba39723bb1ebd6651251b037fbdaecc3f5d87ea",
                        @"a97c956f5b0d1776484b2f5a69a132e26783eb331cad764a5820740f6cd43e69",
                        "6d08f7775b670d0fdc960343801fef2f55cc44fa14154f92b9a72e9f9f65aa12") ||
         matchesRuntime(@"9192baa0dcad06393655ffbff6cd3f1c3633fd8dc99d28e8d22240858bee3e5f",
                        @"acdd30dddf12f8e1bcf18a6225f5ab0716cf56d538db1c43b856b9385ad99859",
                        "70ee124e86b55a82a30e992c5eac514771db0738fd8cbe80e9e673441bedf845") ||
         matchesRuntime(@"d108b670e8b6f72b871ce6d9c5309c3c3ac62db9f298f5ea7769c2e157cd7571",
                        @"aa1c2435cfd3f042e5364255a3defc9d1e7bf25c0ae9342cef9f2ec71435cc53",
                        "10132205c37b398ba2cf396a924119330c5e13a982e51a131b717dfbf5373e38") ||
         matchesRuntime(@"e5fc31e89324ef08e012176799fbdc323f3812544f2bd5a78d8e8c41bc2a079f",
                        @"f94e65c1b07db065bc6fafcd0c820554de5e471d6e4a104a1f6858c3da7cb4f5",
                        "e8e16674722ff24e0074270a94ea3b74997bbd80f3446934c7c6c18646000ee4"));
    if ((!sameRuntime && !previousRuntime) || ![d[@"worldSHA256"] isEqual:@(world.c_str())] ||
        ![d[@"optimizerWeightsSHA256"]
            isEqual:@"80f49305b15da996d877e91044f1c01e92ffbd6b28ee97b0fa3d757a4d63e582"])
        throw std::runtime_error("Replaying this file requires its recorded world, shader and checkpoint");
    auto scalar = [&](NSString *name, double low, double high, bool whole = false) {
        id v = d[name];
        if (![v isKindOfClass:NSNumber.class])
            throw std::runtime_error("Missing recorded solver setting");
        double value = [v doubleValue];
        if (!std::isfinite(value) || value < low || value > high || (whole && std::floor(value) != value))
            throw std::runtime_error("Invalid recorded solver setting");
    };
    scalar(@"repairSweeps", 1, 128, true);
    scalar(@"learnedIterations", 1, 8, true);
    scalar(@"iterations", 1, 128, true);
    scalar(@"shear", .001, 350);
    scalar(@"friction", 0, 10);
    scalar(@"newton", 0, 1, true);
    scalar(@"dt", .0001, .020001);
    if (std::abs([d[@"dt"] doubleValue] - .02 / sub) > 1.e-8)
        throw std::runtime_error("Unexpected recorded time step");
    auto finiteRow = [](id row, unsigned width) {
        if (![row isKindOfClass:NSArray.class] || [row count] != width) return false;
        for (id number in row)
            if (![number isKindOfClass:NSNumber.class] || !std::isfinite([number doubleValue]))
                return false;
        return true;
    };
    auto vectors = [&](id rows, unsigned width, unsigned count) {
        if (![rows isKindOfClass:NSArray.class] || [rows count] != count) return false;
        for (id row in rows) if (!finiteRow(row, width)) return false;
        return true;
    };
    if (![frames[0] isKindOfClass:NSDictionary.class] || ![frames[0][@"positions"] isKindOfClass:NSArray.class])
        throw std::runtime_error("Invalid recorded initial state");
    unsigned n = unsigned([frames[0][@"positions"] count]), side = unsigned(std::sqrt(n));
    if (side * side != n || side < 3 || side > 48 || !vectors(frames[0][@"positions"], 3, n))
        throw std::runtime_error("Invalid recorded mesh");
    // Simulate alongside the destination so a validated file can replace it atomically.
    fs::path tmp = output.parent_path() / (std::string(".numi-replay-") + NSUUID.UUID.UUIDString.UTF8String);
    if (!fs::create_directory(tmp))
        throw std::runtime_error("Could not create a private replay folder");
    const fs::path candidateRecording = tmp / "recording.json";
    struct Remove {
        fs::path p;
        ~Remove() {
            std::error_code e;
            fs::remove(p / "actions.f32", e);
            fs::remove(p / "recording.json", e);
            fs::remove(p, e);
        }
    } cleanup{tmp};
    auto actions = tmp / "actions.f32";
    std::ofstream stream(actions, std::ios::binary);
    for (NSUInteger k = 0; k < frames.count; ++k) {
        if (![frames[k] isKindOfClass:NSDictionary.class])
            throw std::runtime_error("Invalid recording frame");
        NSDictionary *f = frames[k];
        if (!finiteRow(f[@"q"], 9) || !vectors(f[@"pads"], 7, 2) || !vectors(f[@"padStart"], 4, 2))
            throw std::runtime_error("Incomplete recorded Panda joints or fingertip poses");
        if (!k) continue;
        NSArray *u = f[@"action"];
        if (![u isKindOfClass:NSArray.class] || u.count != 9 || [f[@"steps"] unsignedIntegerValue] != k ||
            !vectors(f[@"positions"], 3, n) || [f[@"status"] unsignedIntValue] != 0)
            throw std::runtime_error("Incomplete accepted substep");
        if ((k - 1) % sub) {
            if (![u isEqual:frames[k - 1][@"action"]])
                throw std::runtime_error("Control changed within a tick");
            continue;
        }
        for (id v in u) {
            if (![v isKindOfClass:NSNumber.class] || !std::isfinite([v floatValue]) ||
                std::abs([v floatValue]) > 1)
                throw std::runtime_error("Invalid joint command");
            float a = [v floatValue];
            stream.write((const char *)&a, 4);
        }
    }
    stream.close();
    if (!stream)
        throw std::runtime_error("Could not stage recorded commands");
    setenv("NUMI_TOWEL_FRICTION_LAW", speedBased ? "fixed-speed" : "fixed-distance", 1);
    setenv("NUMI_TOWEL_SUBSTEPS", std::to_string(sub).c_str(), 1);
    setenv("NUMI_TOWEL_REPAIR_SWEEPS", [d[@"repairSweeps"] stringValue].UTF8String, 1);
    setenv("NUMI_TOWEL_NEWTON", [d[@"newton"] boolValue] ? "1" : "0", 1);
    setenv("NUMI_TOWEL_LEARNED_ITERATIONS", [d[@"learnedIterations"] stringValue].UTF8String, 1);
    NSString *solver = d[@"solver"];
    if (![solver isEqual:@"neural"] && ![solver isEqual:@"lbfgs"] && ![solver isEqual:@"vbd"] && ![solver isEqual:@"tangent"])
        throw std::runtime_error("Unknown recorded solver");
    setenv("NUMI_TOWEL_MODE", solver.UTF8String, 1);
    std::vector<std::string> args = {argv[0],
                                     root.string(),
                                     project.string(),
                                     [key substringFromIndex:6].UTF8String,
                                     std::to_string((frames.count - 1) / sub),
                                     candidateRecording.string(),
                                     std::to_string(side),
                                     [d[@"iterations"] stringValue].UTF8String,
                                     std::to_string([d[@"shear"] doubleValue] / 35.),
                                     [d[@"friction"] stringValue].UTF8String,
                                     actions.string(),
                                     solver.UTF8String};
    std::vector<char *> av;
    for (auto &s : args)
        av.push_back(s.data());
    if (simulate(int(av.size()), av.data()))
        throw std::runtime_error("Replay failed to complete the recorded controls");
    NSArray *other = readRecording(candidateRecording)[@"frames"];
    if (other.count != frames.count)
        throw std::runtime_error("Replay duration changed");
    double worst = 0, total = 0, aImpulse[2] = {}, bImpulse[2] = {}, dt = [d[@"dt"] doubleValue];
    std::array<double, 2> referencePeak{}, maximumForceError{};
    // The seven arm coordinates are radians and the last two coordinates are metres.
    constexpr double armLimitRad = .001, travelLimitM = .0005, padLimitM = .0005;
    double armError = 0, travelError = 0, padError = 0, radiusError = 0, worstTrackingRatio = 0;
    NSUInteger worstTrackingFrame = 0;
    NSString *worstTrackingChannel = @"";
    auto track = [&](double error, double limit, double &peak, NSUInteger frame, NSString *channel) {
        peak = std::max(peak, error);
        if (error / limit > worstTrackingRatio) {
            worstTrackingRatio = error / limit;
            worstTrackingFrame = frame;
            worstTrackingChannel = channel;
        }
    };
    NSArray *armNames = @[@"Joint 1", @"Joint 2", @"Joint 3", @"Joint 4", @"Joint 5", @"Joint 6", @"Joint 7"];
    NSArray *fingerNames = @[@"Left finger travel", @"Right finger travel"];
    NSArray *padNames = @[@"Left pad", @"Right pad"];
    for (NSUInteger k = 0; k < frames.count; ++k) {
        NSArray *expectedQ = frames[k][@"q"], *actualQ = other[k][@"q"];
        for (unsigned j = 0; j < 9; ++j) {
            double error = std::abs([expectedQ[j] doubleValue] - [actualQ[j] doubleValue]);
            if (j < 7) track(error, armLimitRad, armError, k, armNames[j]);
            else track(error, travelLimitM, travelError, k, fingerNames[j - 7]);
        }
        for (NSString *key in @[@"pads", @"padStart"]) {
            for (unsigned j = 0; j < 2; ++j) {
                NSArray *u = frames[k][key][j], *v = other[k][key][j];
                double displacement = std::hypot([u[0] doubleValue] - [v[0] doubleValue],
                                                 [u[1] doubleValue] - [v[1] doubleValue],
                                                 [u[2] doubleValue] - [v[2] doubleValue]);
                track(displacement, padLimitM, padError, k, padNames[j]);
                // The radius is an authored dimension, constant through the fold.
                track(std::abs([u[3] doubleValue] - [v[3] doubleValue]), 1.e-7, radiusError, k, padNames[j]);
            }
        }
        NSArray *a = frames[k][@"positions"], *b = other[k][@"positions"];
        if (a.count != n || b.count != n)
            throw std::runtime_error("Replay mesh changed");
        double sq = 0;
        for (unsigned i = 0; i < n; ++i) {
            NSArray *u = a[i], *v = b[i];
            if (u.count != 3 || v.count != 3)
                throw std::runtime_error("Invalid vertex");
            for (unsigned j = 0; j < 3; ++j) {
                double delta = [u[j] doubleValue] - [v[j] doubleValue];
                sq += delta * delta;
            }
        }
        worst = std::max(worst, std::sqrt(sq / n));
        total += sq;
        for (unsigned j = 0; j < 2; ++j) {
            NSArray *u = frames[k][@"pads"][j], *v = other[k][@"pads"][j];
            if (u.count != 7 || v.count != 7)
                throw std::runtime_error("Invalid pad wrench");
            auto mag = [](NSArray *p) {
                return std::hypot([p[4] doubleValue], [p[5] doubleValue], [p[6] doubleValue]);
            };
            const double expected = mag(u);
            referencePeak[j] = std::max(referencePeak[j], expected);
            const double vectorError = std::hypot([u[4] doubleValue] - [v[4] doubleValue],
                                                  [u[5] doubleValue] - [v[5] doubleValue],
                                                  [u[6] doubleValue] - [v[6] doubleValue]);
            maximumForceError[j] = std::max(maximumForceError[j], vectorError);
            if (k) {
                aImpulse[j] += dt * expected;
                bImpulse[j] += dt * mag(v);
            }
        }
    }
    if (previousRuntime && ![frames isEqualToArray:other])
        throw std::runtime_error("Replay differs from the saved physical frames");
    double force = 0;
    for (unsigned j = 0; j < 2; ++j) {
        double load = std::max(aImpulse[j], bImpulse[j]);
        if (load > 1.e-7)
            force = std::max(force, std::abs(aImpulse[j] - bImpulse[j]) / load);
    }
    // Apply the existing two-percent force budget to each signed reaction.
    // A numerical floor in newtons accommodates effectively unloaded pads.
    const bool vectorsMatch = maximumForceError[0] <= std::max(1.e-7, .02 * referencePeak[0]) &&
                              maximumForceError[1] <= std::max(1.e-7, .02 * referencePeak[1]);
    const bool accepted = worst <= .0005 && force <= .02 && vectorsMatch && worstTrackingRatio <= 1;
    if (accepted) fs::rename(candidateRecording, output);
    std::cout << "{\"replay\":" << (accepted ? "true" : "false") << ",\"substeps\":" << frames.count - 1
              << ",\"positionRmsM\":" << std::sqrt(total / (n * frames.count)) << ",\"worstFrameRmsM\":" << worst
              << ",\"impulseRelativeDifference\":" << force
              << ",\"peakArmJointErrorRad\":" << armError << ",\"peakFingerTravelErrorM\":" << travelError
              << ",\"peakPadCenterErrorM\":" << padError << ",\"peakPadRadiusErrorM\":" << radiusError
              << ",\"trackingWithinLimits\":" << (worstTrackingRatio <= 1 ? "true" : "false")
              << ",\"worstTrackingFrame\":" << worstTrackingFrame
              << ",\"worstTrackingChannel\":\"" << [worstTrackingChannel UTF8String] << "\""
              << ",\"leftPeakVectorErrorN\":" << maximumForceError[0]
              << ",\"rightPeakVectorErrorN\":" << maximumForceError[1] << "}\n";
    return accepted ? 0 : 1;
}
