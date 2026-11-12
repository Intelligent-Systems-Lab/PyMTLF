"""The FL procedures of this node, and the route from a notifCorreId to its participant."""

from __future__ import annotations

import threading

from py_mtlf.clients.model_training import ModelTrainingClient
from py_mtlf.clients.nwdaf_context import NwdafContextClient
from py_mtlf.config import FLServerSettings
from py_mtlf.core.experiment_recording import ExperimentRecorder
from py_mtlf.core.fl.participant import Participant, ProcedureSpec
from py_mtlf.core.fl.procedure import FLProcedure, ProcedureEnv
from py_mtlf.core.fl.round_model_adrf import ModelTransport
from py_mtlf.core.fl.training_ops import TrainingOperations
from py_mtlf.core.fl.workspace import FLWorkspace
from py_mtlf.core.fl_experiment import FLExperimentRegistry
from py_mtlf.wire.internal_api import TRAINING_CALLBACK_PATH
from py_mtlf.wire.ml_model_training import NwdafMLModelTrainNotif


class FLProcedureTable:
    def __init__(
        self,
        *,
        server_settings: FLServerSettings,
        nwdaf_context: NwdafContextClient,
        workspace: FLWorkspace,
        training: ModelTrainingClient,
        experiments: FLExperimentRegistry,
        recorder: ExperimentRecorder | None,
    ) -> None:
        self._nwdaf_context = nwdaf_context
        self._experiments = experiments
        self._lock = threading.RLock()
        self._procedures: dict[str, FLProcedure] = {}
        self._routes: dict[str, FLProcedure] = {}
        self._closing = False
        self._env = ProcedureEnv(
            settings=server_settings,
            workspace=workspace,
            operations=TrainingOperations(training, recorder),
            callback_uri=self._callback_uri,
            server_id=lambda: self._nwdaf_context.get().nf_instance_id,
            bind=self._bind,
            unbind=self._unbind,
            discard=self._discard,
        )

    def start(
        self,
        spec: ProcedureSpec,
        *,
        transport: ModelTransport | None,
        reservation_id: str = "",
    ) -> FLProcedure:
        """A procedure for spec; with a reservation it is attached to the running experiment."""
        if not spec.ml_correlation_id.strip():
            raise ValueError("FL procedure requires mlCorreId")
        with self._lock:
            if self._closing:
                raise RuntimeError("FL Server is closing")
            if spec.ml_correlation_id in self._procedures:
                raise RuntimeError("FL procedure already exists")
            procedure = FLProcedure(self._env, spec, transport, reservation_id)
            self._procedures[spec.ml_correlation_id] = procedure
        if reservation_id:
            try:
                self._experiments.attach_server(
                    reservation_id, spec.ml_correlation_id, spec.ml_correlation_id
                )
            except Exception:
                with self._lock:
                    del self._procedures[spec.ml_correlation_id]
                raise
        return procedure

    def get(self, ml_correlation_id: str) -> FLProcedure:
        with self._lock:
            return self._procedures[ml_correlation_id]

    def receive_notification(self, notification: NwdafMLModelTrainNotif) -> None:
        procedure, participant = self._route(notification.notification_correlation_id)
        procedure.receive(participant, notification)

    def notification_record_context(self, notif_correlation_id: str) -> tuple[str, str, str] | None:
        """(mlCorreId, subscription ID, participant NF instance ID) of a notification's route."""
        try:
            procedure, participant = self._route(notif_correlation_id)
        except KeyError:
            return None
        return procedure.ml_correlation_id, participant.subscription_id, participant.nf_instance_id

    def close(self) -> None:
        """Refuse new procedures and cancel the running ones."""
        with self._lock:
            self._closing = True
            procedures = tuple(self._procedures.values())
        for procedure in procedures:
            procedure.cancel("FL Server is closing")

    def _route(self, notification_correlation_id: str) -> tuple[FLProcedure, Participant]:
        with self._lock:
            procedure = self._routes.get(notification_correlation_id)
        if procedure is None:
            raise KeyError(notification_correlation_id)
        for participant in procedure.participants:
            if participant.notification_correlation_id == notification_correlation_id:
                return procedure, participant
        raise KeyError(notification_correlation_id)

    def _callback_uri(self, notification_correlation_id: str) -> str:
        endpoint = self._nwdaf_context.get().mtlf_endpoint
        return f"{endpoint}{TRAINING_CALLBACK_PATH}/{notification_correlation_id}"

    def _bind(self, notification_correlation_id: str, procedure: FLProcedure) -> None:
        with self._lock:
            self._routes[notification_correlation_id] = procedure

    def _unbind(self, notification_correlation_id: str) -> None:
        with self._lock:
            self._routes.pop(notification_correlation_id, None)

    def _discard(self, procedure: FLProcedure) -> None:
        with self._lock:
            for route in [key for key, value in self._routes.items() if value is procedure]:
                del self._routes[route]
            if self._procedures.get(procedure.ml_correlation_id) is procedure:
                del self._procedures[procedure.ml_correlation_id]
        if procedure.reservation_id and self._experiments.for_server_process(
            procedure.ml_correlation_id
        ):
            self._experiments.detach_server(procedure.reservation_id, procedure.ml_correlation_id)
