from flagsmith import Flagsmith
from flagsmith.analytics import EventProcessorConfig
from flagsmith.models import DefaultFlag
from app.core.config import settings


def default_flag_handler(feature_name: str) -> DefaultFlag:
    defaults = {
        "ocr_pipeline_experiment": DefaultFlag(enabled=True, value="gemini_vision"),
        "enable_gemini_vision": DefaultFlag(enabled=True, value=None),
        "ocr_confidence_threshold": DefaultFlag(enabled=True, value="0.75"),
    }
    return defaults.get(feature_name, DefaultFlag(enabled=False, value=None))


flagsmith_client = Flagsmith(
    environment_key=settings.FLAGSMITH_SERVER_KEY,
    enable_local_evaluation=True,
    environment_refresh_interval_seconds=15,
    enable_events=True,
    event_processor_config=EventProcessorConfig(max_buffer_items=1),
    default_flag_handler=default_flag_handler,
)


def assign_ocr_variant(submission_id: str) -> str:
    try:
        flag = flagsmith_client.get_experiment_flag(
            "ocr_pipeline_experiment",
            identifier=submission_id,
        )
        return str(flag.value or "gemini_vision")
    except Exception as exc:
        print(f"Flagsmith variant assignment failed, using default: {exc}")
        return "gemini_vision"


def is_gemini_enabled() -> bool:
    try:
        flags = flagsmith_client.get_environment_flags()
        return flags.is_feature_enabled("enable_gemini_vision")
    except Exception as exc:
        print(f"Flagsmith kill-switch check failed, defaulting to True: {exc}")
        return True


def get_confidence_threshold() -> float:
    try:
        flags = flagsmith_client.get_environment_flags()
        raw = flags.get_feature_value("ocr_confidence_threshold")
        return float(raw) if raw is not None else 0.75
    except Exception:
        return 0.75


def record_grade_outcome(
    submission_id: str,
    confidence: float,
    threshold: float | None = None,
) -> None:
    cutoff = threshold if threshold is not None else get_confidence_threshold()
    if confidence >= cutoff:
        try:
            flagsmith_client.track_event(
                "high_confidence_grade",
                identifier=submission_id,
                value=round(confidence, 3),
            )
        except Exception as exc:
            print(f"Flagsmith event tracking failed: {exc}")