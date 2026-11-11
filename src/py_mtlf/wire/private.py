from pydantic import BaseModel, ConfigDict, Field


class SelectedTarget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    nf_instance_id: str = Field(min_length=1, alias="nfInstanceId")
    nf_service_instance_id: str = Field(min_length=1, alias="nfServiceInstanceId")
    service_name: str = Field(min_length=1, alias="serviceName")
    api_root: str = Field(min_length=1, alias="apiRoot")
