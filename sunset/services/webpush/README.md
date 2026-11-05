# WebPushService

Notifications to browsers and installed web apps through the standard Push API, signed with VAPID: Chrome, Firefox, Edge, Safari on the Mac, and web apps added to the home screen of an iPhone or iPad (iOS 16.4+). No Apple or Google developer account; each browser's push service is reached at the subscription the page hands over.

Install deps via the extra: `pip install "sunset-core[webpush]"` (pulls `pywebpush`).

## Config

Read from environment variables (or Secret Manager in non-local envs):

| Key                 | Purpose                                                                  |
| ------------------- | ------------------------------------------------------------------------ |
| `VAPID_PUBLIC_KEY`  | The `applicationServerKey` the page subscribes with (base64url)          |
| `VAPID_PRIVATE_KEY` | Its private half (base64url, raw 32 bytes)                               |
| `VAPID_SUBJECT`     | A contact for the push services: `mailto:ops@acme.com` or an https URL   |

Generate the pair once, and keep it: every subscription is bound to the public key it was made with, so a new pair silently orphans them all.

```bash
python -m sunset.services.webpush
```

Apple refuses a push whose subject is not a real `mailto:` or `https:` contact.

## Usage

```python
from sunset.services import PushResult, WebPushService

push = WebPushService.get_instance()
result = await push.send(
    subscription,  # {"endpoint": ..., "keys": {"p256dh": ..., "auth": ...}} as the browser gave it
    {"title": "Deposit received", "body": "Mariage Rossi", "url": "/events/42"},
    topic="deposit-42",  # optional: replaces a pending push with the same topic
)
if result is PushResult.GONE:
    ...  # the app was removed or the permission revoked: delete the subscription
```

`send` never raises: `SENT`, `GONE` (404/410, delete it) or `FAILED` (no keys, push service down, refused; keep it). The payload is what the service worker's `push` event reads; keep it under 3 KB.

The server posts to whatever endpoint a page hands over, so `send` only reaches the push services of Chrome, Edge, Firefox and Safari, never follows a redirect, and never logs an endpoint (it is a credential). Check a subscription before storing it with `push_endpoint_allowed(endpoint)` from `sunset.services.webpush`.

## The page side

- A service worker shows the notification on `push` (`self.registration.showNotification`) and opens the page on `notificationclick`. Every push must show a notification: Safari revokes the permission of a site that pushes silently.
- `registration.pushManager.subscribe({ userVisibleOnly: true, applicationServerKey: VAPID_PUBLIC_KEY })`, then send `subscription.toJSON()` to your API and store it per user and device.
- On iPhone, push exists only in the app added to the home screen (Share › Add to Home Screen, which needs a web app manifest with `display: "standalone"`), and the permission can only be asked from a tap.
