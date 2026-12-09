"""Refresh the Kaggle OAuth access token before it expires.
Works around kagglesdk's inverted expiry check (it refreshes only 30 min *after* expiry)."""
import time
from datetime import datetime, timedelta, timezone

from kagglesdk import KaggleClient, KaggleCredentials

while True:
    try:
        with KaggleClient() as client:
            creds = KaggleCredentials.load(client=client)
            exp = creds._access_token_expiration
            if exp is None or exp < datetime.now(timezone.utc) + timedelta(minutes=45):
                creds.refresh_access_token()
                print(time.strftime("%H:%M"), "refreshed, new expiry", creds._access_token_expiration, flush=True)
    except Exception as e:
        print(time.strftime("%H:%M"), "refresh failed:", repr(e)[:200], flush=True)
    time.sleep(600)
