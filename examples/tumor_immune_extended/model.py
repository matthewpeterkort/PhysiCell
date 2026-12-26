"""Build the extended tumor–immune experiment directly from Python inputs."""

import physicell_api as api
from physicell import Model


def microenvironment():
    """Set diffusion, decay and boundary values for the four fields."""
    return api.Microenvironment(
        substrates=[
            api.Substrate(
                name="debris",
                units="dimensionless",
                id=0,
                initialCondition=0.0,
                physicalParameterSet=api.Physical(diffusionCoefficient=1.0, decayRate=0.0),
                dirichletBoundaryCondition=api.FixedBoundary(enabled=False, value=0.0),
                dirichletOptions=[
                    api.FixedBoundary(id="xmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="xmax", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymin", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymax", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmax", enabled=False, value=0.0),
                ],
            ),
            api.Substrate(
                name="oxygen",
                units="dimensionless",
                id=1,
                initialCondition=38.0,
                physicalParameterSet=api.Physical(diffusionCoefficient=100000.0, decayRate=0.1),
                dirichletBoundaryCondition=api.FixedBoundary(enabled=True, value=38.0),
                dirichletOptions=[
                    api.FixedBoundary(id="xmin", enabled=True, value=38.0),
                    api.FixedBoundary(id="xmax", enabled=True, value=38.0),
                    api.FixedBoundary(id="ymin", enabled=True, value=38.0),
                    api.FixedBoundary(id="ymax", enabled=True, value=38.0),
                    api.FixedBoundary(id="zmin", enabled=True, value=20.0),
                    api.FixedBoundary(id="zmax", enabled=True, value=20.0),
                ],
            ),
            api.Substrate(
                name="IFN-gamma",
                units="dimensionless",
                id=2,
                initialCondition=0.0,
                physicalParameterSet=api.Physical(diffusionCoefficient=1000.0, decayRate=0.1),
                dirichletBoundaryCondition=api.FixedBoundary(enabled=False, value=0.0),
                dirichletOptions=[
                    api.FixedBoundary(id="xmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="xmax", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymin", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymax", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmax", enabled=False, value=0.0),
                ],
            ),
            api.Substrate(
                name="IL-10",
                units="dimensionless",
                id=3,
                initialCondition=0.0,
                physicalParameterSet=api.Physical(diffusionCoefficient=1000.0, decayRate=0.1),
                dirichletBoundaryCondition=api.FixedBoundary(enabled=False, value=0.0),
                dirichletOptions=[
                    api.FixedBoundary(id="xmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="xmax", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymin", enabled=False, value=0.0),
                    api.FixedBoundary(id="ymax", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmin", enabled=False, value=0.0),
                    api.FixedBoundary(id="zmax", enabled=False, value=0.0),
                ],
            ),
        ],
        options=api.FieldOptions(calculateGradients=True, trackInternalizedSubstratesInEachAgent=False),
    )


def rules():
    """Keep the CBHG rows inline, including the final newline."""
    return api.Ruleset(
        version=3.0,
        protocol="CBHG",
        format="csv",
        csvData="""\
tumor,pressure,decreases,cycle entry,0,0.25,3,0
tumor,oxygen,increases,cycle entry,0.0072,21.5,4,0
tumor,oxygen,decreases,necrosis,0,3.75,8,0
tumor,damage,increases,apoptosis,0.023,45,16,0
tumor,dead,increases,debris secretion,0.017,0.1,10,1
M0 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M0 macrophage,contact with dead cell,increases,transform to M1 macrophage,0.05,0.1,10,0
M0 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
M1 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M1 macrophage,oxygen,decreases,transform to M2 macrophage,0,5,4,0
M1 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
M2 macrophage,contact with dead cell,decreases,migration speed,0.1,0.1,4,0
M2 macrophage,dead,increases,debris secretion,0.017,0.1,10,1
naive T cell,IL-10,decreases,transform to CD8 T cell,0,0.25,2,0
naive T cell,IFN-gamma,increases,transform to CD8 T cell,0.01,0.25,2,0
naive T cell,dead,increases,debris secretion,0.017,0.1,10,1
CD8 T cell,IL-10,decreases,attack tumor,0,0.25,2,0
CD8 T cell,IL-10,decreases,migration speed,0.1,0.25,2,0
CD8 T cell,contact with tumor,decreases,migration speed,0.1,0.1,2,0
CD8 T cell,IFN-gamma,increases,cycle entry,0.00041,0.25,2,0
CD8 T cell,IL-10,increases,transform to exhausted T cell,0.005,0.25,4,0
CD8 T cell,dead,increases,debris secretion,0.017,0.1,10,1
exhausted T cell,dead,increases,debris secretion,0.017,0.1,10,1
""",
        enabled=True,
    )


def tumor():
    return api.CellDefinition(
        name="tumor",
        id=0,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=0.00072, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=1.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=5.31667e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0028,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=0.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=0.0,
                persistenceTime=5.0,
                migrationBias=0.0,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="oxygen", enabled=False),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.4,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.0,
                necroticPhagocytosisRate=0.0,
                otherDeadPhagocytosisRate=0.0,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def m0_macrophage():
    return api.CellDefinition(
        name="M0 macrophage",
        id=1,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=0.0, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=1.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=0.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=1.0,
                persistenceTime=5.0,
                migrationBias=0.25,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.1,
                necroticPhagocytosisRate=0.017,
                otherDeadPhagocytosisRate=0.01,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def m1_macrophage():
    return api.CellDefinition(
        name="M1 macrophage",
        id=2,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=0.0, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=1.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=10.0,
                    secretionTarget=1.0,
                    uptakeRate=1.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=1.0,
                persistenceTime=5.0,
                migrationBias=0.25,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.1,
                necroticPhagocytosisRate=0.017,
                otherDeadPhagocytosisRate=0.01,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.01, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def m2_macrophage():
    return api.CellDefinition(
        name="M2 macrophage",
        id=3,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=0.0, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=1.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=1.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=10.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=1.0,
                persistenceTime=5.0,
                migrationBias=0.25,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="debris", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.1,
                necroticPhagocytosisRate=0.017,
                otherDeadPhagocytosisRate=0.01,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def naive_t_cell():
    return api.CellDefinition(
        name="naive T cell",
        id=4,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=7.2e-05, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=1.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=1.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=1.0,
                persistenceTime=5.0,
                migrationBias=0.5,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="IFN-gamma", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.0,
                necroticPhagocytosisRate=0.0,
                otherDeadPhagocytosisRate=0.0,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.001, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def cd8_t_cell():
    return api.CellDefinition(
        name="CD8 T cell",
        id=5,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=7.2e-05, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=1.0, name="CD8 T cell"),
                        api.NamedValue(value=0.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=10.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=1.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=1.0,
                persistenceTime=5.0,
                migrationBias=0.5,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="IFN-gamma", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellBmAdhesionStrength=4.0,
                cellBmRepulsionStrength=10.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.0,
                necroticPhagocytosisRate=0.0,
                otherDeadPhagocytosisRate=0.0,
                attackDamageRate=1.0,
                attackDuration=15.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.1, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def exhausted_t_cell():
    return api.CellDefinition(
        name="exhausted T cell",
        id=6,
        phenotype=api.Phenotype(
            volume=api.CellVolume(
                total=2494.0,
                nuclear=540.0,
                fluidFraction=0.75,
                fluidChangeRate=0.05,
                cytoplasmicBiomassChangeRate=0.0045,
                nuclearBiomassChangeRate=0.0055,
                calcifiedFraction=0.0,
                calcificationRate=0.0,
                relativeRuptureVolume=2.0,
            ),
            cycle=api.Cycle(
                code=5,
                name="live",
                phaseTransitionRates=[
                    api.PhaseTransition(value=0.0, startIndex=0, endIndex=0, fixedDuration=False)
                ],
                standardAsymmetricDivision=api.DivisionProbabilities(
                    enabled=False,
                    probabilities=[
                        api.NamedValue(value=0.0, name="tumor"),
                        api.NamedValue(value=0.0, name="M0 macrophage"),
                        api.NamedValue(value=0.0, name="M1 macrophage"),
                        api.NamedValue(value=0.0, name="M2 macrophage"),
                        api.NamedValue(value=0.0, name="naive T cell"),
                        api.NamedValue(value=0.0, name="CD8 T cell"),
                        api.NamedValue(value=1.0, name="exhausted T cell"),
                    ],
                ),
            ),
            death=[
                api.Death(
                    deathRate=7.2e-05,
                    code=100,
                    name="apoptosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[api.PhaseDuration(value=516.0, index=0, fixedDuration=True)],
                ),
                api.Death(
                    deathRate=0.0,
                    code=101,
                    name="necrosis",
                    parameters=api.DeathParameters(
                        unlysedFluidChangeRate=0.05,
                        lysedFluidChangeRate=0.0,
                        cytoplasmicBiomassChangeRate=0.0166667,
                        nuclearBiomassChangeRate=0.00583333,
                        calcificationRate=0.0,
                        relativeRuptureVolume=2.0,
                    ),
                    phaseDurations=[
                        api.PhaseDuration(value=0.0, index=0, fixedDuration=True),
                        api.PhaseDuration(value=86400.0, index=1, fixedDuration=True),
                    ],
                ),
            ],
            secretion=[
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=0.0, netExportRate=0.0, name="debris"
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="oxygen"
                ),
                api.Secretion(
                    secretionRate=0.0,
                    secretionTarget=1.0,
                    uptakeRate=1.0,
                    netExportRate=0.0,
                    name="IFN-gamma",
                ),
                api.Secretion(
                    secretionRate=0.0, secretionTarget=1.0, uptakeRate=1.0, netExportRate=0.0, name="IL-10"
                ),
            ],
            motility=api.Motility(
                speed=0.01,
                persistenceTime=5.0,
                migrationBias=0.1,
                options=api.MotilityOptions(
                    enabled=True,
                    use2D=True,
                    chemotaxis=api.Chemotaxis(direction=1, substrate="IFN-gamma", enabled=True),
                    advancedChemotaxis=api.AdvancedChemotaxis(
                        enabled=False,
                        normalizeEachGradient=False,
                        chemotacticSensitivities=[
                            api.Sensitivity(value=0.0, substrate="debris"),
                            api.Sensitivity(value=0.0, substrate="oxygen"),
                            api.Sensitivity(value=0.0, substrate="IFN-gamma"),
                            api.Sensitivity(value=0.0, substrate="IL-10"),
                        ],
                    ),
                ),
            ),
            mechanics=api.Mechanics(
                attachmentElasticConstant=0.01,
                attachmentRate=0.0,
                cellCellAdhesionStrength=0.0,
                cellCellRepulsionStrength=10.0,
                detachmentRate=0.0,
                relativeMaximumAdhesionDistance=1.25,
                maximumNumberOfAttachments=12,
                cellAdhesionAffinities=[
                    api.NamedValue(value=1.0, name="tumor"),
                    api.NamedValue(value=1.0, name="M0 macrophage"),
                    api.NamedValue(value=1.0, name="M1 macrophage"),
                    api.NamedValue(value=1.0, name="M2 macrophage"),
                    api.NamedValue(value=1.0, name="naive T cell"),
                    api.NamedValue(value=1.0, name="CD8 T cell"),
                    api.NamedValue(value=1.0, name="exhausted T cell"),
                ],
                options=api.MechanicsOptions(
                    setRelativeEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=1.8),
                    setAbsoluteEquilibriumDistance=api.EquilibriumDistance(enabled=False, value=15.12),
                ),
            ),
            cellInteractions=api.CellInteractions(
                apoptoticPhagocytosisRate=0.0,
                necroticPhagocytosisRate=0.0,
                otherDeadPhagocytosisRate=0.0,
                attackDamageRate=1.0,
                attackDuration=30.0,
                livePhagocytosisRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                attackRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
                fusionRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ],
            ),
            cellTransformations=api.CellTransformations(
                transformationRates=[
                    api.NamedValue(value=0.0, name="tumor"),
                    api.NamedValue(value=0.0, name="M0 macrophage"),
                    api.NamedValue(value=0.0, name="M1 macrophage"),
                    api.NamedValue(value=0.0, name="M2 macrophage"),
                    api.NamedValue(value=0.0, name="naive T cell"),
                    api.NamedValue(value=0.0, name="CD8 T cell"),
                    api.NamedValue(value=0.0, name="exhausted T cell"),
                ]
            ),
            cellIntegrity=api.CellIntegrity(damageRate=0.0, damageRepairRate=0.0),
        ),
        customData=[
            api.CustomDatumEntry(
                key="sample", value=api.CustomDatum(units="dimensionless", conserved=False, value="1.0")
            )
        ],
        initialParameterDistributions=api.ParameterDistributions(enabled=False),
    )


def initial_tissue():
    """Fill sites from the center outward in group order."""
    return api.InitialConditions(
        cellPositions=api.CellPositions(
            enabled=True,
            lattice=api.CellLattice(
                counts=[61, 61, 1],
                originUm=[-540.0, -540.0, 0.0],
                spacingUm=[18.0, 18.0, 18.0],
                groups=[
                    api.LatticeGroup(cellType="tumor", count=2000),
                    api.LatticeGroup(cellType="M0 macrophage", count=400),
                    api.LatticeGroup(cellType="naive T cell", count=400),
                ],
                nearestCenter=True,
            ),
        )
    )


def insertions():
    """Introduce CD8 T cells from opposite sides after one and two days."""
    return [
        api.Insertion(
            time=1440.0,
            lattice=api.CellLattice(
                counts=[4, 25, 1],
                originUm=[-630.0, -216.0, 0.0],
                spacingUm=[18.0, 18.0, 18.0],
                cellType="CD8 T cell",
            ),
        ),
        api.Insertion(
            time=2880.0,
            lattice=api.CellLattice(
                counts=[4, 25, 1],
                originUm=[576.0, -216.0, 0.0],
                spacingUm=[18.0, 18.0, 18.0],
                cellType="CD8 T cell",
            ),
        ),
    ]


def build_model() -> Model:
    config = api.Model(
        domain=api.Domain(
            xMin=-750.0,
            xMax=750.0,
            yMin=-750.0,
            yMax=750.0,
            zMin=-10.0,
            zMax=10.0,
            dx=20.0,
            dy=20.0,
            dz=20.0,
            use2D=True,
        ),
        overall=api.Overall(
            maxTime=7200.0,
            dtDiffusion=0.01,
            dtMechanics=0.1,
            dtPhenotype=6.0,
            timeUnits="min",
            spaceUnits="micron",
        ),
        save=api.Save(folder="output/tumor-immune", fullData=api.FullData(enable=True, interval=30.0)),
        options=api.Options(
            legacyRandomPointsOnSphereInDivide=False, virtualWallAtDomainEdge=True, randomSeed="0"
        ),
        microenvironmentSetup=microenvironment(),
        cellDefinitions=[
            tumor(),
            m0_macrophage(),
            m1_macrophage(),
            m2_macrophage(),
            naive_t_cell(),
            cd8_t_cell(),
            exhausted_t_cell(),
        ],
        cellRules=[rules()],
        initialConditions=initial_tissue(),
        cellInsertions=insertions(),
        userParameters=[
            api.UserParameterEntry(
                key="number_of_cells", value=api.UserParameter(type="int", units="none", value="0")
            )
        ],
    )
    return Model.from_object(config)


if __name__ == "__main__":
    model = build_model()
    result = model.simulate(output_dir="output/tumor-immune-python", snapshots=True)
    print(result.simulation_time, result.time_units, result.cell_count, "cells")
