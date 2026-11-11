import re

from pydantic import BaseModel, ConfigDict, Field

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class DomainModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ModelIdentity(DomainModel):
    model_unique_id: int = Field(ge=0, le=9223372036854775807)


class PrivateError(BaseModel):
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    retryable: bool
    correlation_id: str = ""


class SpecAlignedModel(BaseModel):
    model_config = ConfigDict(extra="allow", populate_by_name=True)
