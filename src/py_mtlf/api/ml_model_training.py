import inspect
import json
from datetime import UTC, datetime
from functools import wraps
from uuid import uuid4

from fastapi import APIRouter, Request, status
from fastapi.responses import JSONResponse, Response

from py_mtlf.api.problems import context_unavailable_response, problem_response
from py_mtlf.core.experiment_recording import TrainingOperation
from py_mtlf.core.fl.client import FLClientCapacityError, FLClientResource
from py_mtlf.wire.internal_api import ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH, TRAINING_CALLBACK_PATH
from py_mtlf.wire.ml_model_training import (
    NwdafMLModelTrainNotif,
    NwdafMLModelTrainSubsc,
    NwdafMLModelTrainSubscPatch,
)
from py_mtlf.wire.training_errors import (
    InvalidMessageError,
    RequirementsError,
)

router = APIRouter(
    prefix=ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH,
    tags=["ml-model-training"],
)
callback_router = APIRouter(prefix=TRAINING_CALLBACK_PATH, tags=["ml-model-training"])


def _received_identity(request: Request, operation: str, arguments: dict):
    """Return (mlCorreId, subscription ID, source NF) recorded for a received operation."""
    payload = arguments.get("payload")
    subscription_id = arguments.get("subscription_id")
    if operation in {"PUT", "PATCH", "DELETE"}:
        client = getattr(request.app.state, "fl_client", None)
        try:
            resource = client.get(subscription_id) if client is not None else None
        except KeyError:
            resource = None
        return (
            resource.representation.ml_correlation_id if resource else None,
            subscription_id,
            None,
        )
    if operation == "NOTIFY":
        procedures = getattr(request.app.state, "fl_procedures", None)
        context = (
            procedures.notification_record_context(payload.notification_correlation_id)
            if procedures is not None
            else None
        )
        return context if context is not None else (None, None, None)
    return getattr(payload, "ml_correlation_id", None), None, None


def _outcome(status_code: int) -> str:
    if status_code < 400:
        return "SUCCESS"
    return "REJECTED" if status_code < 500 else "FAILED"


def _record_received(operation: str):
    def decorate(handler):
        signature = inspect.signature(handler)

        @wraps(handler)
        def wrapped(*args, **kwargs):
            arguments = signature.bind(*args, **kwargs).arguments
            request = arguments["request"]
            recorder = getattr(request.app.state, "experiment_recorder", None)
            started_at = datetime.now(UTC)
            ml_correlation_id, subscription_id, source = _received_identity(
                request, operation, arguments
            )
            payload = arguments.get("payload")
            record = {
                "operation": operation,
                "direction": "RECEIVED",
                "started_at": started_at,
                "source_nf_instance_id": source,
                "message": (
                    payload.model_dump(
                        by_alias=True, exclude_none=True, exclude_unset=True, mode="json"
                    )
                    if payload is not None
                    else None
                ),
            }
            try:
                response = handler(*args, **kwargs)
            except Exception as error:
                if recorder is not None and ml_correlation_id:
                    recorder.record_training_operation(
                        ml_correlation_id=ml_correlation_id,
                        operation=TrainingOperation(
                            outcome="FAILED",
                            subscription_id=subscription_id,
                            cause=str(error),
                            **record,
                        ),
                    )
                raise
            if recorder is not None and ml_correlation_id:
                if operation == "CREATE":
                    location = response.headers.get("Location", "")
                    subscription_id = location.rsplit("/", 1)[-1] if location else None
                cause = None
                if response.status_code >= 400 and response.body:
                    cause = json.loads(response.body).get("cause")
                recorder.record_training_operation(
                    ml_correlation_id=ml_correlation_id,
                    operation=TrainingOperation(
                        outcome=_outcome(response.status_code),
                        subscription_id=subscription_id,
                        cause=cause,
                        **record,
                    ),
                )
            return response

        return wrapped

    return decorate


def _resource_response(
    resource: FLClientResource,
    status_code: int,
    *,
    location: str = "",
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content=resource.representation.model_dump(by_alias=True, exclude_none=True, mode="json"),
        headers={"Location": location} if location else None,
    )


@router.post("", status_code=status.HTTP_201_CREATED)
@_record_received("CREATE")
def create_training_subscription(
    payload: NwdafMLModelTrainSubsc,
    request: Request,
) -> Response:
    if request.app.state.fl_client is None:
        return _role_unavailable("FL Client")
    # Contract section 3.3: the backend builds Location from Go's external API root.
    try:
        api_root = request.app.state.nwdaf_context.get().api_root
    except RuntimeError as error:
        return context_unavailable_response(error)
    try:
        resource = request.app.state.fl_client.create(str(uuid4()), payload)
    except InvalidMessageError as error:
        return _invalid_message(error)
    except RequirementsError as error:
        return _requirements_not_met(error)
    except ValueError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="ML_MODEL_TRAINING_REQS_NOT_MET",
        )
    except FLClientCapacityError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="OVERLOAD",
        )
    except RuntimeError as error:
        return problem_response(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Service Unavailable",
            str(error),
            cause="UNAVAILABLE_ML_MODEL_TRAINING_FOR_ALLEVENTS",
        )
    location = f"{api_root}{ML_MODEL_TRAINING_SUBSCRIPTIONS_PATH}/{resource.subscription_id}"
    return _resource_response(resource, status.HTTP_201_CREATED, location=location)


@router.put("/{subscription_id}")
@_record_received("PUT")
def replace_training_subscription(
    subscription_id: str,
    payload: NwdafMLModelTrainSubsc,
    request: Request,
) -> Response:
    if request.app.state.fl_client is None:
        return _role_unavailable("FL Client")
    try:
        resource = request.app.state.fl_client.replace(subscription_id, payload)
    except KeyError:
        return _not_found(subscription_id)
    except InvalidMessageError as error:
        return _invalid_message(error)
    except RequirementsError as error:
        return _requirements_not_met(error)
    except FLClientCapacityError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="OVERLOAD",
        )
    except RuntimeError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="ML_TRAINING_NOT_COMPLETE",
        )
    return _resource_response(resource, status.HTTP_200_OK)


@router.patch("/{subscription_id}")
@_record_received("PATCH")
def patch_training_subscription(
    subscription_id: str,
    payload: NwdafMLModelTrainSubscPatch,
    request: Request,
) -> Response:
    if request.app.state.fl_client is None:
        return _role_unavailable("FL Client")
    try:
        resource = request.app.state.fl_client.patch(subscription_id, payload)
    except KeyError:
        return _not_found(subscription_id)
    except InvalidMessageError as error:
        return _invalid_message(error)
    except RequirementsError as error:
        return _requirements_not_met(error)
    except ValueError as error:
        # The merged representation failed schema validation.
        return problem_response(
            status.HTTP_400_BAD_REQUEST,
            "Bad Request",
            str(error),
            cause="INVALID_MSG_FORMAT",
        )
    except FLClientCapacityError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="OVERLOAD",
        )
    except RuntimeError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="ML_TRAINING_NOT_COMPLETE",
        )
    return _resource_response(resource, status.HTTP_200_OK)


@router.delete("/{subscription_id}", status_code=status.HTTP_204_NO_CONTENT)
@_record_received("DELETE")
def delete_training_subscription(subscription_id: str, request: Request) -> Response:
    if request.app.state.fl_client is None:
        return _role_unavailable("FL Client")
    try:
        request.app.state.fl_client.delete(subscription_id)
    except KeyError:
        return _not_found(subscription_id)
    except RuntimeError as error:
        return problem_response(
            status.HTTP_403_FORBIDDEN,
            "Forbidden",
            str(error),
            cause="ML_TRAINING_NOT_COMPLETE",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@callback_router.post("/{notif_corre_id}", status_code=status.HTTP_204_NO_CONTENT)
@_record_received("NOTIFY")
def receive_training_notification(
    notif_corre_id: str,
    payload: NwdafMLModelTrainNotif,
    request: Request,
) -> Response:
    if request.app.state.fl_procedures is None:
        return _role_unavailable("FL Server")
    if notif_corre_id != payload.notification_correlation_id:
        return _callback_not_found()
    try:
        request.app.state.fl_procedures.receive_notification(payload)
    except KeyError:
        return _callback_not_found()
    except InvalidMessageError as error:
        return _invalid_message(error)
    except RequirementsError as error:
        return _requirements_not_met(error)
    except ValueError as error:
        return problem_response(
            status.HTTP_400_BAD_REQUEST,
            "Bad Request",
            str(error),
            cause="INVALID_MSG_FORMAT",
        )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


def _callback_not_found() -> Response:
    return problem_response(
        status.HTTP_404_NOT_FOUND,
        "Not Found",
        "ML Model Training callback route was not found",
        cause="RESOURCE_NOT_FOUND",
    )


def _not_found(subscription_id: str) -> Response:
    return problem_response(
        status.HTTP_404_NOT_FOUND,
        "Not Found",
        f"ML Model Training subscription {subscription_id} was not found",
        cause="RESOURCE_NOT_FOUND",
    )


def _role_unavailable(role: str) -> Response:
    return problem_response(
        status.HTTP_503_SERVICE_UNAVAILABLE,
        "Service Unavailable",
        f"{role} role is not enabled",
        cause="SERVICE_NOT_AVAILABLE",
    )


def _requirements_not_met(error: RequirementsError) -> Response:
    return problem_response(
        status.HTTP_403_FORBIDDEN,
        "Forbidden",
        "federated learning requirements are not met",
        cause="ML_MODEL_TRAINING_REQS_NOT_MET",
        invalid_params=[
            {"param": violation.parameter, "reason": violation.reason}
            for violation in error.violations
        ],
    )


def _invalid_message(error: InvalidMessageError) -> Response:
    return problem_response(
        status.HTTP_400_BAD_REQUEST,
        "Bad Request",
        str(error),
        cause="INVALID_MSG_FORMAT",
        invalid_params=[
            {"param": violation.parameter, "reason": violation.reason}
            for violation in error.violations
        ],
    )
