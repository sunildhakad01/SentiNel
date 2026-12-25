# Free hosting analysis

Checked on 25 December 2026. Free plans change often: confirm the provider's current page before relying on a number. "n/v" means that no official figure could be verified.

## Decision

| Need | Choice | Why |
| --- | --- | --- |
| Website | GitHub Pages | Free for public repositories, no sleeping, no card |
| Live inference | The visitor's browser (Pyodide) | No server limits at all |
| API (optional) | Render free web service | Runs the existing Docker image without a paid plan |
| Database (optional) | Supabase or Neon | Permanent free PostgreSQL; Render's own free database expires |
| Training, benchmark | GitHub Actions | Free standard runners for public repositories |
| Model files | Repository and GitHub Releases | The champion is only 300 KB |

**Hugging Face Spaces was the original plan and had to be dropped.** Its documentation now says that Gradio and Docker Spaces need a paid plan to create. Only static Spaces are free.

## Compute

| | GitHub Pages | GitHub Actions | HF Spaces | Streamlit Cloud | Cloudflare Pages | Vercel Hobby | Render free | Koyeb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Runs | Static files | Jobs | Static (Docker, Gradio: paid) | Streamlit apps | Static, Workers | Static, functions | Web service | Containers |
| CPU / RAM | – | Standard runner | 2 vCPU / 16 GB on CPU Basic | up to 2 cores / 2.7 GB | 10 ms CPU per Worker request | 1 vCPU / 2 GB | 0.1 CPU / 512 MB¹ | n/v |
| Persistent disk | Site up to 1 GB | Artifacts expire | No | No | No | No | No | n/v |
| Bandwidth | 100 GB a month (soft) | – | n/v | n/v | n/v | 100 GB a month | n/v | n/v |
| Build limits | 10 min deployment | Job time limits | n/v | n/v | 500 a month; 25 MiB per file | 500 MB Python bundle | n/v | n/v |
| Execution limits | – | – | – | – | 10 ms CPU | 300 s; 4 CPU-hours a month | 750 hours a month | n/v |
| Sleeps when idle | No | – | After 48 h | After 12 h | No | Per request | After 15 min; about 1 min to wake | n/v |
| Background workers | No | Scheduled jobs | No | No | No | No | No | n/v |
| Python / Docker | No / no | Yes / yes | Paid | Yes / no | Limited / no | Yes / no | Yes / yes | Yes / yes |
| Complexity | Low | Low | Low | Low | Low | Medium | Low | Medium |
| Card needed | No | No | No | No | No | No | Reportedly no¹ | Yes |
| Risk of charges | None | None on standard runners in public repositories | None on static | None | Low | Low: usage is capped | None while every service is free | Yes |

¹ From secondary sources; not confirmed on an official page.

**Koyeb** appears to have closed its free Starter plan to new users in 2026. Sources conflict, so it was not considered further.

## Storage and databases

| | Supabase free | Neon free | Render PostgreSQL free | GitHub Releases | Hugging Face Hub |
| --- | --- | --- | --- | --- | --- |
| Capacity | 500 MB database, 1 GB files | 0.5 to 1 GB per project² | 1 GB | Under 2 GiB per file, 1,000 files per release | Best effort for public files; 100 GB private |
| Transfer | 5 GB, plus 5 GB cached | 5 GB | n/v | No stated limit | n/v |
| When idle | Paused after about a week | Suspends after 5 min, wakes on connection | – | – | – |
| Lifetime | Permanent | Permanent | **Expires after 30 days** | Permanent | Permanent |
| Limits | 2 projects | 100 compute hours a month | One database | – | – |
| Card needed | No | No | Reportedly no | No | No |

² Neon's documentation and its blog give different figures.

## Fit with SentiNel

Measured in this project: the API uses 262 MB of memory when idle and 300 MB with two simulations running. CI starts the container with a limit of 512 MB. A tenth of a CPU will be noticeably slower than a laptop, which is one more reason for running demos in the browser.

## Cost

| Item | Monthly cost |
| --- | --- |
| GitHub repository, Pages, Actions, Releases | $0 |
| Pyodide from the jsDelivr CDN | $0 |
| Render, Supabase or Neon, if enabled | $0 on the free plans |
| **Total** | **$0** |

No service with charges is configured, and `render.yaml` requests the free plan only. SentiNel sends no artificial traffic to keep services awake.

## Sources

- GitHub: [Pages limits](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits), [Actions billing](https://docs.github.com/en/billing/concepts/product-billing/github-actions), [Releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
- [Hugging Face Spaces overview](https://huggingface.co/docs/hub/spaces-overview)
- [Render free instances](https://render.com/docs/free)
- [Supabase pricing](https://supabase.com/pricing)
- [Neon plans](https://neon.com/docs/introduction/plans)
- [Vercel limits](https://vercel.com/docs/limits)
- [Cloudflare Pages limits](https://developers.cloudflare.com/pages/platform/limits/)
- [Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app)
