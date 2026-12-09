"""
cyEDM: fast empirical dynamic modelling in Cython.

Standard methods (cyEDM.edm)
    Embed                  delay-coordinate embedding
    SimplexProjection      nearest-neighbour forecast
    SMapCoefficients       local linear (S-Map) fit
    PredictDimension       embedding-dimension test (simplex)
    PredictNonlinear       nonlinearity test (S-Map theta)

Causality (cyEDM.ccm)
    CrossMap               cross mapping with any library
    CCM                    convergent cross mapping

Nested-Library Analysis (cyEDM.methods)
    NestedLibraryAnalysis  parameter transfer across nested library intervals
"""
from .edm     import Embed, SimplexProjection, SMapCoefficients, PredictDimension, PredictNonlinear
from .ccm     import CrossMap, CCM
from .methods import NestedLibraryAnalysis

__version__ = "0.1.0"

__all__ = ["Embed", "SimplexProjection", "SMapCoefficients", "PredictDimension", "PredictNonlinear",
           "CrossMap", "CCM",
           "NestedLibraryAnalysis"]
