#include "configure_cell_model.h"

#include "cell_config.h"

#include "io/input/yaml_config.h"
#include "simulation/cell/model/model.h"

namespace PhysiCell {

Signal_Behavior configure_cell_model(Config_Node model, BioFVM::Microenvironment& field,
                                     Cell_Definitions& definitions)
{
    definitions.add(field);
    initialize_default_cell_definition(field, definitions);
    configure_cell_definitions(model, field, definitions);
    return Signal_Behavior(definitions, field);
}

}
