"""Minimum allocations for the agent and verifier in a Harbor task."""

import math
import re
from fractions import Fraction

from pydantic import BaseModel, Field, field_validator, model_validator

from deepgym.sandboxes.protocol import SandboxResources


class ResourceTable(BaseModel, frozen=True):
    """Parse current CPU and memory fields and legacy memory units."""

    cpus: int | None = Field(default=None, gt=0, strict=True)
    memory_mb: int | None = Field(default=None, gt=0, strict=True)

    @field_validator('cpus', mode='before')
    @classmethod
    def whole_cores(cls, value: object) -> object:
        """Round fractional cores up for a provider that needs an integer."""
        return math.ceil(value) if isinstance(value, float) and math.isfinite(value) else value

    @model_validator(mode='before')
    @classmethod
    def legacy_memory(cls, data: object) -> object:
        """Read Harbor's older K, M and G forms without losing a partial MiB."""
        if not isinstance(data, dict) or 'memory' not in data:
            return data
        size = re.fullmatch(r'(\d+(?:\.\d+)?)([KMG])', str(data['memory']).strip().upper())
        if not size:
            raise ValueError('memory must be a size such as 512M or 2G')
        amount = Fraction(size[1]) * {'K': Fraction(1, 1024), 'M': 1, 'G': 1024}[size[2]]
        mb = math.ceil(amount)
        if data.get('memory_mb', mb) != mb:
            raise ValueError('conflicting memory and memory_mb')
        return {**data, 'memory_mb': mb}

    def resources(self, defaults: SandboxResources = SandboxResources()) -> SandboxResources:
        """Apply this phase's overrides to the task's allocation."""
        return SandboxResources(self.cpus or defaults.cpus, self.memory_mb or defaults.memory_mb)
