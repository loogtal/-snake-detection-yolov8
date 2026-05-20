"""
Snake Detection - WhatsApp Alert System
Sends instant notifications via Twilio API when a snake is detected.
"""

import os
from twilio.rest import Client

# Load credentials from environment variables (never hardcode secrets)
ACCOUNT_SID = os.environ["TWILIO_ACCOUNT_SID"]
AUTH_TOKEN  = os.environ["TWILIO_AUTH_TOKEN"]
FROM_NUMBER = os.environ["TWILIO_FROM"]   # e.g. "whatsapp:+14155238886"
TO_NUMBER   = os.environ["ALERT_TO"]      # e.g. "whatsapp:+66xxxxxxxxx"

MESSAGE = "🚨 Snake detected by the camera! Please check immediately!"


def send_whatsapp_alert(message: str = MESSAGE) -> None:
    """Send a WhatsApp message via Twilio API."""
    client = Client(ACCOUNT_SID, AUTH_TOKEN)
    client.messages.create(
        body=message,
        from_=FROM_NUMBER,
        to=TO_NUMBER,
    )
