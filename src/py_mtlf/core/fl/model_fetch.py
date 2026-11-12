"""The one way an FL Client obtains a model its parent delivered."""

from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.core.artifacts import ArtifactMetadata
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_round_model_distribution import RoundModelDistribution
from py_mtlf.wire.ml_model import MLEventNotification


class ModelFetcher:
    """Download a delivered model by mLFileAddr, or retrieve it from ADRF by mLModelAdrf.

    The downloaded archive belongs to the procedure (mlCorreId), so deleting the training
    resource releases it.
    """

    def __init__(
        self,
        workspace: FLWorkspace,
        round_models: RoundModelDistribution,
        nwdaf_context: NwdafContextClient,
    ) -> None:
        self._workspace = workspace
        self._round_models = round_models
        self._nwdaf_context = nwdaf_context

    def fetch(
        self,
        model: MLEventNotification,
        ml_correlation_id: str,
        label: str,
    ) -> ArtifactMetadata:
        if model.model_adrf is not None:
            if model.model_unique_id is None:
                raise RuntimeError("an ADRF model reference requires modelUniqueId")
            retrieved = self._round_models.retrieve(
                reference=model.model_adrf,
                model_unique_id=model.model_unique_id,
                consumer_nf_instance_id=self._nwdaf_context.get().nf_instance_id,
            )
            return self._workspace.download_adrf_archive(
                retrieved.model_url,
                ml_correlation_id,
                label,
                expected_size=retrieved.model_size,
                owner_plan_id=ml_correlation_id,
            ).metadata
        if model.model_file_address is None:
            raise RuntimeError("the model reference has neither mLFileAddr nor mLModelAdrf")
        return self._workspace.download(
            str(model.model_file_address.model_url),
            ml_correlation_id,
            label,
            owner_plan_id=ml_correlation_id,
        )
