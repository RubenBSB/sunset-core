"""Prints a new VAPID key pair: `python -m sunset.services.webpush`."""

from sunset.services.webpush import generate_vapid_keys

public, private = generate_vapid_keys()
print(f"VAPID_PUBLIC_KEY={public}")
print(f"VAPID_PRIVATE_KEY={private}")
