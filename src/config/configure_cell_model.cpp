#include "configure_cell_model.h"

#include "load_cell_rules.h"
#include "yaml_config.h"
#include "cell_model/model.h"

namespace PhysiCell {

Signal_Behavior configure_cell_model(Config_Node model, BioFVM::Microenvironment& field,
                                     Cell_Definitions& definitions)
{
    definitions.add(field);
    initialize_default_cell_definition(field, definitions);
    configure_cell_definitions(model, field, definitions);
    Signal_Behavior signals(definitions, field);
    setup_cell_rules(model.get("cell_rules"), signals, definitions);
    return signals;
}

}
