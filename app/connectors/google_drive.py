
import os

from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import Flow
from googleapiclient.discovery import build

from app.config import settings

import re

from io import BytesIO

from googleapiclient.http import MediaIoBaseDownload


# Permission requested from Google.
# This scope allows reading Drive files but not modifying them.
SCOPES = [
    "https://www.googleapis.com/auth/drive.readonly"
]

SUPPORTED_MIME_TYPES = [
    "application/pdf",
    "application/vnd.google-apps.document",
    "text/plain",
]


def create_oauth_flow(state=None, code_verifier=None):
    """
    Creates a Google OAuth Flow object.

    The code_verifier is preserved between the authorization
    request and callback to support PKCE.
    """

    client_config = {
        "web": {
            "client_id": settings.GOOGLE_CLIENT_ID,
            "client_secret": settings.GOOGLE_CLIENT_SECRET,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [
                settings.GOOGLE_REDIRECT_URI
            ]
        }
    }

    flow = Flow.from_client_config(
        client_config=client_config,
        scopes=SCOPES,
        state=state,
        code_verifier=code_verifier
    )

    flow.redirect_uri = settings.GOOGLE_REDIRECT_URI

    return flow

def get_authorization_url():
    """
    Generates Google's authorization URL and preserves
    the PKCE code verifier for the callback.
    """

    flow = create_oauth_flow()

    authorization_url, state = flow.authorization_url(
        access_type="offline",
        include_granted_scopes="true",
        prompt="select_account consent"
    )

    return authorization_url, state, flow.code_verifier

def exchange_code_for_tokens(code, state, code_verifier):
    """
    Exchanges Google's authorization code for credentials
    using the original PKCE code verifier.
    """

    flow = create_oauth_flow(
        state=state,
        code_verifier=code_verifier
    )

    flow.fetch_token(code=code)

    credentials = flow.credentials

    save_credentials(credentials)

    return credentials

def save_credentials(credentials):
    """
    Saves Google OAuth credentials to a local JSON file.
    """

    token_path = Path(settings.GOOGLE_TOKEN_PATH)

    token_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    token_path.write_text(credentials.to_json())

    # Restrict access to the token file on Unix-like systems.
    if os.name == "posix":
        token_path.chmod(0o600)


def load_credentials():
    """
    Loads saved credentials and refreshes them if necessary.
    """

    token_path = Path(settings.GOOGLE_TOKEN_PATH)

    if not token_path.exists():
        return None

    credentials = Credentials.from_authorized_user_file(
        str(token_path),
        SCOPES
    )

    if credentials.expired and credentials.refresh_token:
        credentials.refresh(Request())
        save_credentials(credentials)

    if not credentials.valid:
        return None

    return credentials


def is_drive_connected():
    """
    Returns True when valid Google Drive credentials are available.
    """

    try:
        return load_credentials() is not None
    except Exception:
        return False


def get_connected_user_info(service=None):
    """
    Returns the connected Google account's email and display name using Drive about.get.
    """

    try:
        if service is None:
            if not is_drive_connected():
                return None
            service = get_drive_service()

        about = service.about().get(
            fields="user(displayName,emailAddress)"
        ).execute()
        user = about.get("user") or {}
        return {
            "email": user.get("emailAddress"),
            "name": user.get("displayName"),
        }
    except Exception:
        return None


def get_changes_start_page_token(service=None):
    """
    Retrieves the current Google Drive Changes API start page token.
    """

    if service is None:
        service = get_drive_service()

    response = service.changes().getStartPageToken(
        supportsAllDrives=False
    ).execute()

    return response.get("startPageToken")


def list_drive_changes(page_token, service=None):
    """
    Retrieves incremental changes from Google Drive since `page_token`.

    Returns:
        Tuple of (changes_list, new_start_page_token).
    """

    if service is None:
        service = get_drive_service()

    all_changes = []
    next_page_token = page_token
    new_start_page_token = None

    while next_page_token:
        response = service.changes().list(
            pageToken=next_page_token,
            spaces="drive",
            includeRemoved=True,
            pageSize=100,
            fields=(
                "nextPageToken, "
                "newStartPageToken, "
                "changes(fileId, removed, file(id, name, mimeType, modifiedTime, trashed, size, webViewLink))"
            ),
        ).execute()

        all_changes.extend(response.get("changes", []))

        if "newStartPageToken" in response:
            new_start_page_token = response["newStartPageToken"]

        next_page_token = response.get("nextPageToken")

    return all_changes, new_start_page_token


def get_drive_service():
    """
    Creates an authenticated Google Drive API service.
    """

    credentials = load_credentials()

    if credentials is None:
        raise RuntimeError(
            "Google Drive is not connected. Please authenticate first."
        )

    service = build(
        "drive",
        "v3",
        credentials=credentials,
        cache_discovery=False
    )

    return service


def list_drive_files():
    """
    Retrieves supported files from the connected Google Drive.

    Supports:
    - PDF
    - Google Docs
    - TXT

    Handles pagination so that we can retrieve more than
    one page of files.
    """

    service = get_drive_service()

    # Google Drive MIME types for supported documents.
    supported_mime_types = [
        "application/pdf",
        "application/vnd.google-apps.document",
        "text/plain"
    ]

    # Build the Drive API search query.
    mime_conditions = " or ".join(
        [
            f"mimeType = '{mime_type}'"
            for mime_type in supported_mime_types
        ]
    )

    query = f"trashed = false and ({mime_conditions})"

    all_files = []
    next_page_token = None

    while True:

        response = service.files().list(
            q=query,
            pageSize=100,
            pageToken=next_page_token,
            orderBy="modifiedTime desc",
            fields=(
                "nextPageToken, "
                "files(id, name, mimeType, modifiedTime, "
                "size, webViewLink)"
            )
        ).execute()

        files = response.get("files", [])

        all_files.extend(files)

        next_page_token = response.get("nextPageToken")

        # No more pages available.
        if not next_page_token:
            break

    return all_files


def download_drive_file(file_id, file_name, mime_type):
    """
    Downloads a supported Google Drive file and saves it locally.

    Supported formats:
- PDF
- TXT
- Google Docs (exported as DOCX)
    """

    service = get_drive_service()

    supported_types = [
        "application/pdf",
        "text/plain",
        "application/vnd.google-apps.document"
    ]

    if mime_type not in supported_types:
        raise ValueError(
            f"Unsupported file type: {mime_type}"
        )

    # Google Docs must be exported as docs.
    if mime_type == "application/vnd.google-apps.document":

        request = service.files().export_media(
    fileId=file_id,
    mimeType=(
        "application/vnd.openxmlformats-officedocument."
        "wordprocessingml.document"
    )
)

        # Exported Google Docs will be saved as DOCX.
        file_name = file_name + ".docx"

    else:

        # PDF and TXT files can be downloaded directly.
        request = service.files().get_media(
            fileId=file_id
        )

    # Download the file into memory first.
    file_buffer = BytesIO()

    downloader = MediaIoBaseDownload(
        file_buffer,
        request
    )

    done = False

    while not done:

        status, done = downloader.next_chunk()

    # Convert the original filename into a safe filename.
    safe_name = re.sub(
        r"[^a-zA-Z0-9._-]",
        "_",
        file_name
    )

    # Include the Google Drive ID to prevent filename collisions.
    local_file_name = f"{file_id}_{safe_name}"

    # Define the local storage location.
    storage_path = Path(settings.DOCUMENT_STORAGE_PATH)

    storage_path.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = storage_path / local_file_name

    # Write downloaded bytes to the local file.
    downloaded_content = file_buffer.getvalue()

    if not downloaded_content:
        raise RuntimeError(
            f"Downloaded file is empty: {file_name}"
        )

    file_path.write_bytes(downloaded_content)

    return str(file_path)