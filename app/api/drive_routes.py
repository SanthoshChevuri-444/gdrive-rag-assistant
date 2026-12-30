
import time
import logging

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from fastapi.responses import RedirectResponse

from app.api.dependencies import get_ingestion_service
from app.api.rag_routes import _run_background_sync
from app.config import settings
from app.services.ingestion import IngestionService

from app.connectors.google_drive import (
    get_authorization_url,
    exchange_code_for_tokens
)



from app.connectors.google_drive import (
    get_authorization_url,
    exchange_code_for_tokens,
    get_connected_user_info,
    is_drive_connected,
    list_drive_files
)
router = APIRouter()

logger = logging.getLogger(__name__)


@router.get("/auth/status")
def google_auth_status():
    """
    Reports whether Google Drive OAuth credentials are connected and valid,
    along with the connected Google account email when available.
    """

    connected = is_drive_connected()
    user_info = get_connected_user_info() if connected else None
    return {
        "connected": connected,
        "email": user_info.get("email") if user_info else None,
        "name": user_info.get("name") if user_info else None,
    }

# Stores OAuth state and its corresponding PKCE verifier.
# Valid for 10 minutes.
oauth_states = {}

STATE_EXPIRY_SECONDS = 600


@router.get("/auth/google")
def authenticate_google():
    """
    Starts Google OAuth authentication.
    """

    authorization_url, state, code_verifier = (
        get_authorization_url()
    )

    current_time = time.monotonic()

    # Remove expired authentication attempts.
    expired_states = [
        key
        for key, data in oauth_states.items()
        if current_time - data["created_at"] > STATE_EXPIRY_SECONDS
    ]

    for key in expired_states:
        oauth_states.pop(key, None)

    # Preserve the original PKCE verifier.
    oauth_states[state] = {
        "created_at": current_time,
        "code_verifier": code_verifier
    }

    return RedirectResponse(
        url=authorization_url,
        status_code=302
    )


@router.get("/auth/callback")
def google_callback(
    background_tasks: BackgroundTasks,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
):
    """
    Handles Google's OAuth callback.
    """

    if error:
        raise HTTPException(
            status_code=400,
            detail=f"Google authorization failed: {error}"
        )

    if not code or not state:
        raise HTTPException(
            status_code=400,
            detail="Missing authorization code or state."
        )

    # Retrieve and consume the original state.
    oauth_data = oauth_states.pop(state, None)

    if oauth_data is None:
        raise HTTPException(
            status_code=400,
            detail="Invalid or expired OAuth state."
        )

    created_at = oauth_data["created_at"]

    if time.monotonic() - created_at > STATE_EXPIRY_SECONDS:
        raise HTTPException(
            status_code=400,
            detail="OAuth state has expired. Please try again."
        )

    code_verifier = oauth_data["code_verifier"]

    try:
        credentials = exchange_code_for_tokens(
            code=code,
            state=state,
            code_verifier=code_verifier
        )

        if not credentials.valid:
            raise HTTPException(
                status_code=400,
                detail="Google returned invalid credentials."
            )

        ingestion_service.db.update_sync_state(
            last_sync_status="running",
            last_sync_error=None,
        )
        background_tasks.add_task(_run_background_sync, ingestion_service, True)

        return RedirectResponse(
            url=f"{settings.FRONTEND_URL}/sources?connected=true",
            status_code=302
        )

    except HTTPException:
        raise

    except Exception:
        logger.exception(
            "Google OAuth token exchange failed."
        )

        raise HTTPException(
            status_code=400,
            detail="Could not complete Google authentication."
        )




@router.get("/drive/files")
def get_google_drive_files():
    """
    Returns supported files from the connected Google Drive.
    """

    try:
        files = list_drive_files()

        return {
            "status": "success",
            "total_files": len(files),
            "files": files
        }

    except RuntimeError as error:
        raise HTTPException(
            status_code=401,
            detail=str(error)
        )

    except Exception:
        logger.exception(
            "Failed to retrieve Google Drive files."
        )

        raise HTTPException(
            status_code=502,
            detail="Could not retrieve files from Google Drive."
        )
