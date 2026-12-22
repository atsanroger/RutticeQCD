// The Bridge++ side of tests/gauge_from_bridge.cu: links in both layouts of its device fields and
// what its operators make of random spinors, written to a file. It is compiled in the build tree
// of a Bridge++ with lib_alt_Accel, with the flags of its test programs, and is not part of the
// cmake build here. Arguments: the 4^3 x 8 configuration conf_04040408.txt and the output file.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "lib/Communicator/communicator.h"
#include "lib/Field/field_G.h"
#include "lib/IO/bridgeIO.h"
#include "lib/IO/gaugeConfig.h"
#include "lib/Parameters/commonParameters.h"
#include "lib/Parameters/parameters.h"
#include "lib/ResourceManager/threadManager.h"
#include "lib/bridge_init_factory.h"
#include "lib_alt/bridge_alt_init.h"
#include "lib_alt_Accel/bridge_alt_accel.h"
#include "lib_alt_Accel/Field/afield.h"
#include "lib_alt_Accel/Field/afield-inc.h"
#include "lib_alt_Accel/Field/aindex_eo.h"
#include "lib_alt_Accel/Field/aindex_lex.h"
#include "lib_alt_Accel/Fopr/afopr_Domainwall_5din_eo.h"
#include "lib_alt_Accel/Fopr/afopr_Wilson.h"

typedef AField<double, ACCEL> Device;

static FILE* file;

// The device array of `field`, copied back, to the file.
static void write(Device& field, size_t reals) {
    field.update_host();
    fwrite(field.ptr(0), sizeof(double), reals, file);
}

static void randomize(Device& field, size_t reals, std::mt19937_64& random) {
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (size_t i = 0; i < reals; ++i) field.ptr(0)[i] = uniform(random);
    field.update_device();
}

int main(int argc, char* argv[]) {
    Communicator::init(&argc, &argv);
    if (argc != 3) return EXIT_FAILURE;
    CommonParameters::init(std::vector<int>{4, 4, 4, 8}, std::vector<int>{1, 1, 1, 1}, 3);
    Communicator::setup();
    ThreadManager::init(1);
    bridge_init_factory();
    Parameters main_params;
    main_params.set_int("number_of_thread", 1);
    main_params.set_int("device_number_offset", 0);
    bridge_alt_init(main_params);

    const int vol = CommonParameters::Nvol();
    const int Ls = 8;
    const std::vector<int> boundary = {1, 1, 1, -1};
    Field_G links(vol, 4);
    GaugeConfig("Text").read(links, argv[1]);
    file = fopen(argv[2], "wb");
    std::mt19937_64 random(2026);

    // The links as set_config of the operators stores them.
    AIndex_lex<double, ACCEL> lexical;
    AIndex_eo<double, ACCEL> even_odd;
    Device u(18, vol, 4);
    convert_gauge(lexical, u, links);
    write(u, 72 * vol);
    convert_gauge(even_odd, u, links);
    write(u, 72 * vol);

    {
        Parameters params;
        params.set_double("hopping_parameter", 0.12);
        params.set_int_vector("boundary_condition", boundary);
        params.set_string("gamma_matrix_type", "Dirac");
        params.set_string("verbose_level", "General");
        AFopr_Wilson<Device> wilson(params);
        wilson.set_config(&links);
        wilson.set_mode("D");
        Device in(24, vol, 1), out(24, vol, 1);
        randomize(in, 24 * vol, random);
        wilson.mult(out, in);
        write(in, 24 * vol);
        write(out, 24 * vol);
    }
    {
        Parameters params;
        params.set_double("quark_mass", 0.1);
        params.set_double("domain_wall_height", 1.0);
        params.set_int("extent_of_5th_dimension", Ls);
        params.set_double("coefficient_b", 1.5);
        params.set_double("coefficient_c", 0.5);
        params.set_double("parameter_alpha", 1.0);
        params.set_int_vector("boundary_condition", boundary);
        params.set_string("kernel_type", "Wilson");
        params.set_string("gamma_matrix_type", "Dirac");
        params.set_string("implementation", "5d");
        params.set_string("verbose_level", "General");
        AFopr_Domainwall_5din_eo<Device> domainwall(params);
        domainwall.set_config(&links);
        const size_t reals = 24 * Ls * (vol / 2);
        for (const char* mode : {"Deo", "Doe"}) {
            Device in(24 * Ls, vol / 2, 1), out(24 * Ls, vol / 2, 1);
            randomize(in, reals, random);
            domainwall.mult(out, in, mode);
            write(in, reals);
            write(out, reals);
        }
    }
    fclose(file);
    bridge_alt_fin();
    Communicator::finalize();
    return EXIT_SUCCESS;
}
