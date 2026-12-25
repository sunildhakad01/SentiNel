# Security and privacy

## Data protection

- There are no fields for card numbers, CVV codes, PINs, names or addresses. Unknown fields are rejected, and identifiers that pass the check for a payment card number are refused.
- Identifiers must be pseudonyms.
- Simulations in the browser send no data to a server. The engine itself is downloaded from the jsDelivr CDN, which sees the visitor's IP address. There are no analytics or cookies. The theme preference stays in local storage.
- Retention is limited; see [database schema](database_schema.md#retention).

## What visitors cannot do

| Forbidden | Enforced by |
| --- | --- |
| Change the shared champion or online model | Administrator key; simulations use separate instances |
| Delete records | No delete endpoint exists |
| Start training workflows | Administrator key, cooldown, and a repository token that only the server holds |
| Read credentials | Secrets come from the environment and are never returned |
| Open another visitor's simulation | Random token per session, stored as a hash |

Tests in `tests/test_api.py` cover each of these.

## Threats and controls

| Threat | Control |
| --- | --- |
| Exhausting the free server | Rate limits, body limit, three simulation slots, bounded length and lifetime |
| Tampered model file | SHA-256 checked before loading. Champion files are JSON. |
| Malicious pickle | Only online checkpoints use pickle. Their checksum is verified first, and they are read only from the project's own database. |
| Replayed or concurrent feedback | Idempotent handling and a unique constraint |
| Injection into workflows | Inputs are passed through environment variables, never pasted into scripts |
| Vulnerable dependencies | Pinned versions with weekly `pip-audit`, `npm audit` and CodeQL |
| Leaked secrets | gitleaks scans the complete history |
| Cross-site access | Explicit CORS origins; security headers |

A checksum stored next to a checkpoint detects damage, not an attacker who can already write to the database.

## Secrets

| Secret | Where | Needed for |
| --- | --- | --- |
| `SENTINEL_DATABASE_URL` | Render | API |
| `SENTINEL_ADMIN_API_KEY` | Render, generated | Administration |
| `SENTINEL_GITHUB_TOKEN` | Render, optional | Starting retraining. Fine-grained, this repository only, *Actions: write* |
| `RENDER_DEPLOY_HOOK_URL` | GitHub Actions secret | Deployment |

The frontend contains no secret. `VITE_API_URL` is public.

## Not covered

No formal penetration test or certification has been done. SentiNel does not claim PCI DSS, GDPR or banking compliance. Report problems as described in [SECURITY.md](../SECURITY.md).
