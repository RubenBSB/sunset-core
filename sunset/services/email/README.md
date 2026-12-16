# Services email

Deux services indépendants :

- **`EmailSendService`** : envoi via Amazon SES v2, Resend, SendGrid ou journal local.
- **`EmailService`** : réception IMAP, décrite plus bas.

Installation : `pip install "sunset-core[email]"` (boto3, resend, sendgrid, aioimaplib).
Pour SES seul : `pip install "sunset-core[ses]"`. Les SDK sont importés à la demande ;
le moteur `log` ne nécessite aucun SDK email.

## EmailSendService

### Configuration

Variables d’environnement (ou Secret Manager, sauf les identifiants AWS gérés par boto3) :

| Variable | Rôle | Défaut |
| --- | --- | --- |
| `EMAIL_ENGINE` | `ses`, `resend`, `sendgrid` ou `log` | `resend` |
| `EMAIL_FROM` | Expéditeur, par exemple `Équipe <bonjour@example.com>` | `onboarding@resend.dev` |
| `AWS_REGION` | Région SES, prioritaire sur `SES_REGION` | — |
| `SES_REGION` | Région SES si `AWS_REGION` est vide ou absente | — |
| `SES_CONFIGURATION_SET` | Configuration set SES pour événements et suivi | Aucun |
| `RESEND_API_KEY` | Clé Resend | — |
| `SENDGRID_API_KEY` | Clé SendGrid | — |

SES utilise la chaîne standard d’identifiants boto3 : variables `AWS_ACCESS_KEY_ID`,
`AWS_SECRET_ACCESS_KEY` et éventuellement `AWS_SESSION_TOKEN`, profil (`AWS_PROFILE`),
ou rôle IAM. Aucun identifiant AWS n’est lu dans Secret Manager par ce service.
`is_enabled()` vaut vrai dès qu’une région SES est définie ; il ne valide ni les
identifiants, ni le domaine, ni les quotas. Pour `log`, il vaut toujours vrai.

### Compatibilité

```python
from sunset.services import EmailSendService

ok = await EmailSendService.get_instance().send(
    to="user@example.com",
    subject="Bienvenue",
    html="<p>Bonjour</p>",
    text="Bonjour",
    # from_email="Équipe <bonjour@example.com>",
    # attachments=[Attachment("rider.pdf", pdf_bytes, "application/pdf")],
)
```

`attachments` (optionnel, sur `send()` et `send_message()`) joint des fichiers au
mail sur tous les moteurs : `from sunset.services.email import Attachment`.
`cc` (optionnel, liste d’adresses) met des destinataires en copie.

La signature de `send()` est conservée. Cette méthode délègue à `send_message()`
et retourne uniquement `result.ok`. Les appels bloquants des SDK s’exécutent dans
un thread. Les erreurs de configuration ou du fournisseur retournent un échec,
sans exception vers l’appelant. L’annulation d’une tâche asyncio reste propagée.

### Envoi en nombre avec SES

Configurer `EMAIL_ENGINE=ses`, `AWS_REGION=eu-west-3`, un `EMAIL_FROM` vérifié et,
si nécessaire, `SES_CONFIGURATION_SET=newsletter`. Le worker appelle la méthode
suivante **une fois par destinataire** avec ses propres liens de désinscription :

```python
from sunset.services import EmailSendService, SendResult

sender = EmailSendService.get_instance()
result: SendResult = await sender.send_message(
    to="destinataire@example.com",
    subject="Les nouvelles de votre territoire",
    html=(
        "<p>Bonjour, voici les nouvelles auxquelles vous êtes inscrit.</p>"
        "<p>Équipe de campagne — 1 rue Exemple, 75001 Paris</p>"
        '<a href="https://app.example.com/n/u/JETON">Se désinscrire</a>'
    ),
    text=(
        "Bonjour, voici les nouvelles auxquelles vous êtes inscrit.\n"
        "Équipe de campagne — 1 rue Exemple, 75001 Paris\n"
        "Se désinscrire : https://app.example.com/n/u/JETON"
    ),
    from_email="Prénom Nom <lettre@news.bysunsetai.com>",
    reply_to="equipe@example.com",
    headers={
        "List-Unsubscribe": (
            "<https://app.example.com/n/u/JETON>, "
            "<mailto:unsubscribe@news.bysunsetai.com?subject=JETON>"
        ),
        "List-Unsubscribe-Post": "List-Unsubscribe=One-Click",
    },
    configuration_set="newsletter",
    tags={"newsletter_id": "42", "recipient_id": "123"},
)
# Le worker persiste result.message_id si result.ok ; sinon il examine
# result.uncertain, result.retryable et result.error pour décider du traitement.
# Ne jamais renvoyer automatiquement si result.uncertain est vrai.
```

`headers` et `tags` sont des dictionnaires de chaînes ; `reply_to` est une adresse.
SES reçoit les en-têtes dans `Content.Simple.Headers`, le texte dans `Body.Text`,
la réponse dans `ReplyToAddresses` et les tags dans `EmailTags`.
Voir le [contrat officiel SES v2](https://docs.aws.amazon.com/boto3/latest/reference/services/sesv2/client/send_email.html).
Resend et SendGrid reçoivent aussi texte, adresse de réponse et en-têtes, et
renvoient un identifiant lorsqu’il est disponible. `configuration_set` et `tags`
sont spécifiques à SES et ignorés par ces deux moteurs. Avec SES,
`configuration_set=None` utilise le défaut ; `""` le désactive pour cet envoi.

`SendResult` expose `ok: bool`, `message_id: str | None`, `retryable: bool`,
`error: str | None` et `uncertain: bool = False`. Un succès signifie que le
fournisseur a accepté le message, pas qu’il est arrivé en boîte de réception.
Pour un échec (`ok=False`), les trois cas sont :

| Cas | `retryable` | `uncertain` | Exemples et traitement |
| --- | --- | --- | --- |
| À réessayer | `True` | `False` | Connexion refusée, échec DNS ou délai de connexion avant envoi ; réponse HTTP 429, 5xx explicite ou code de limitation. Le worker peut réessayer avec temporisation. |
| Incertain | `False` | `True` | Délai de lecture, réponse interrompue, délai générique ou erreur inattendue après l’appel d’envoi au SDK. La requête a pu être acceptée : ne jamais renvoyer automatiquement. |
| Définitif | `False` | `False` | Autres 4xx, rejet du message, identité non vérifiée, compte suspendu ou en pause, configuration ou SDK absent. Corriger la cause avant un nouvel envoi. |

`retryable` et `uncertain` ne sont jamais vrais ensemble. Une `ConnectionError`
Requests n’est réessayable que si sa cause identifie un échec de connexion avant
l’envoi ; une coupure pendant la réponse ou une cause inconnue reste incertaine.
Les erreurs de préparation avant l’appel d’envoi sont définitives ; les erreurs
connues de validation ou d’identifiants SES le restent aussi pendant cet appel.

**Ne jamais renvoyer un incertain automatiquement**, même après un délai : le
fournisseur a pu accepter l’email, et une reprise peut créer un doublon.
Le worker conserve cet état pour le rapprocher des événements du fournisseur
ou permettre une vérification manuelle. Seul `retryable=True` autorise une reprise
automatique. `send()` conserve son résultat booléen et retourne `False` dans les
trois cas ; une file d’envoi doit donc utiliser `send_message()`.

Le service n’effectue aucune reprise automatique SES. Le worker gère débit,
quotas, montée en charge et temporisation.

### Délivrabilité et intégration Sillon

Avant la production :

- Vérifier le domaine d’envoi dans la région SES choisie ; activer Easy DKIM
  2048 bits, un MAIL FROM personnalisé (`bounce.news.bysunsetai.com`) avec SPF,
  et DMARC aligné. Sortir du bac à sable SES et vérifier les quotas autorisés.
- Configurer les événements du configuration set (livraisons, rebonds, plaintes,
  rejets et, si souhaité, ouvertures/clics) vers le traitement SNS du projet.
- Fournir HTML et texte cohérents, une identité et une adresse postale, la raison
  de réception, un lien visible et les deux en-têtes de désinscription. Les
  destinations HTTPS et mailto de l’exemple doivent réellement être traitées.
- Exclure désinscrits, rebonds définitifs et plaintes avant chaque envoi ; gérer
  consentement, qualité des listes, débit et montée en charge côté application.

Ces éléments contribuent à la délivrabilité ; aucun moteur ne garantit l’absence
de classement en spam. Resend exige aussi un domaine vérifié en production.

Sillon doit appeler `send_message()`, passer son `NEWSLETTER_CONFIGURATION_SET`
en `configuration_set` et enregistrer `message_id` dans `provider_message_id`.
Les variables `NEWSLETTER_*` restent gérées par Sillon. Pour choisir le moteur
newsletter indépendamment des emails de service, créer une instance dédiée de
`EmailSendService` et lui affecter `engine` depuis `NEWSLETTER_ENGINE` (défaut
`log`), sans modifier le singleton partagé des emails transactionnels.

### Développement local

Avec `EMAIL_ENGINE=log`, aucun email ne sort, même si une clé Resend est présente.
Le service écrit au niveau INFO les destinataires, contenu et options, puis
renvoie `SendResult(ok=True, message_id="log-<uuid>")`. Utiliser des données de
développement : contenu et liens de désinscription figurent dans les journaux.

---

## EmailService (IMAP)

IMAP-based email listener using IDLE for real-time email notifications. Supports Gmail, Outlook, and custom IMAP servers.

## Setup

### Env Vars

Add to `sunset.env.yaml`:

```yaml
secrets:
  EMAIL_ADDRESS: "bot@example.com"
  EMAIL_PASSWORD: "app-specific-password"
  IMAP_HOST: "imap.gmail.com"   # Optional, default
  IMAP_PORT: "993"              # Optional, default
```

For Gmail, use an App Password (not your regular password).

## Usage

```python
from sunset.services.email import EmailService

email_service = EmailService()

# Register callback for new emails
async def handle_email(parsed_email):
    print(f"From: {parsed_email['from']}")
    print(f"Subject: {parsed_email['subject']}")
    print(f"Text: {parsed_email['text']}")
    for attachment in parsed_email['attachments']:
        print(f"Attachment: {attachment['filename']} ({attachment['size']} bytes)")

email_service.on_new_email(handle_email)

# Start listening (runs IMAP IDLE loop with auto-reconnect)
await email_service.start_listener()

# Fetch recent emails manually
emails = await email_service.fetch_recent_emails(count=10)

# Stop on shutdown
await email_service.stop_listener()
```

### Parsed email structure

```python
{
    "message_id": str,
    "from": str,
    "to": str,
    "cc": str | None,
    "subject": str,
    "date": str,
    "text": str,       # Plain text body
    "html": str,       # HTML body
    "attachments": [{"filename": str, "content_type": str, "size": int, "data": bytes}],
    "reply_to": str | None,
    "in_reply_to": str | None,
}
```

## API Reference

### `EmailService()`

Singleton. No constructor args — reads secrets via `SecretsService`.

### Key Methods

- `on_new_email(callback)` — Register async callback for incoming emails
- `start_listener()` / `stop_listener()` — IMAP IDLE loop with auto-reconnect (async)
- `fetch_recent_emails(count=10) -> list[dict]` (async)
- `mark_as_read(message_id)` (async)
