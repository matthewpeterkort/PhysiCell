// Repack each reader's native object for field-by-field inspection in pytest.
#include "io/input/model_config.h"

#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>

namespace
{
void write_model(const physicell_api::ModelT& model, const char* path)
{
    flatbuffers::FlatBufferBuilder builder;
    physicell_api::FinishModelBuffer(builder, physicell_api::Model::Pack(builder, &model));
    std::ofstream output;
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output.open(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(builder.GetBufferPointer()), builder.GetSize());
    output.close();
}
}

int main(int argc, char** argv)
{
    if (argc != 5) return 2;
    try
    {
        write_model(PhysiCell::Model_Config(argv[1]).object(), argv[3]);
        std::ifstream input(argv[2], std::ios::binary);
        const std::vector<std::uint8_t> bytes(std::istreambuf_iterator<char>{input}, {});
        write_model(PhysiCell::FlatBuffer_Model(bytes).object(), argv[4]);
    }
    catch (const std::exception& error)
    {
        std::cerr << "src/schema/model.fbs:1: PC002 reader failed: " << error.what()
                  << "\nFix: Check the YAML and binary inputs against the generated Model fields.\n";
        return 1;
    }
}
