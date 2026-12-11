"""Application error hierarchy."""

from __future__ import annotations


class AnalysisError(Exception):
    """Base class for all expected analysis failures."""


class ConfigurationError(AnalysisError):
    """Invalid configuration or CLI options."""


class DocumentReadError(AnalysisError):
    """The input file could not be read or decoded."""


class UnsupportedDocumentFormatError(DocumentReadError):
    """The input file format has no registered reader."""


class EmptyDocumentError(AnalysisError):
    """The input contains no analyzable text."""


class SegmentationError(AnalysisError):
    """The text could not be split into sentences."""


class MetricError(AnalysisError):
    """A metric cannot be computed for the given scores."""


class ModelError(AnalysisError):
    """The language model could not be loaded or used."""


class ModelNotAvailableError(ModelError):
    """The model is not present locally and downloading is disabled."""


class TokenizerError(ModelError):
    """The model tokenizer is missing or incompatible."""


class ScoringError(ModelError):
    """The model produced unusable scores."""


class ReportError(AnalysisError):
    """A report or its visualisation could not be written."""
