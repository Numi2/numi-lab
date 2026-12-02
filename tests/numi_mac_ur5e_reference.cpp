// Companion to numi_mac_ur5e_benchmark.py. Link only this benchmark to MuJoCo.
#include <mujoco/mujoco.h>
#include <array>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 4 || std::strcmp(mj_versionString(), "4.0.1") != 0)
        return 1;
    char error[1024]{};
    mjModel* model = mj_loadXML(argv[1], nullptr, error, sizeof(error));
    if (!model || model->nu != 6 || model->nq != 6 || model->nkey == 0 || model->opt.timestep != 0.002) {
        std::cerr << "Expected the stock 2 ms UR5e scene. " << error;
        return 2;
    }
    mjData* data = mj_makeData(model);
    if (!data)
        return 3;
    std::array<std::array<float, 6>, 200> commands;
    std::ifstream clip(argv[2], std::ios::binary);
    if (!clip.read(reinterpret_cast<char*>(commands.data()), sizeof(commands)) || clip.peek() != EOF)
        return 4;
    std::ofstream trace(argv[3]);
    trace << std::setprecision(17);
    for (int repeat = 0; repeat < 3; ++repeat) {
        mj_resetDataKeyframe(model, data, 0);
        mj_forward(model, data);
        const auto start = std::chrono::steady_clock::now();
        for (const auto& action : commands) {
            for (int i = 0; i < model->nu; ++i)
                data->ctrl[i] = double(action[i]) * model->actuator_ctrlrange[2 * i + 1];
            for (int substep = 0; substep < 10; ++substep)
                mj_step(model, data);
            if (repeat == 2) {
                double normal = 0;
                for (int i = 0; i < data->ncon; ++i) {
                    const auto& c = data->contact[i];
                    if (model->geom_bodyid[c.geom[0]] == 0 || model->geom_bodyid[c.geom[1]] == 0) {
                        mjtNum wrench[6]{};
                        mj_contactForce(model, data, i, wrench);
                        normal += wrench[0];
                    }
                }
                trace << normal;
                for (int i = 0; i < 6; ++i)
                    trace << ' ' << data->qpos[i];
                for (int i = 0; i < 6; ++i)
                    trace << ' ' << data->actuator_force[i];
                trace << '\n';
            }
        }
        if (repeat < 2) {
            const auto elapsed = std::chrono::steady_clock::now() - start;
            std::cout << std::setprecision(10) << std::chrono::duration<double, std::milli>(elapsed).count()
                      << '\n';
        }
    }
    mj_deleteData(data);
    mj_deleteModel(model);
    return trace.good() ? 0 : 5;
}
