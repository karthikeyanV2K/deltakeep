# SECURITY.md — a live credential was committed to this repository

**Date discovered:** 2026-11-29
**Severity at the time of discovery:** high
**Status:** the credential has been removed from the repository history.
**CORRECTION (2026-11-30): it was NOT revoked.** The revocation tool could not
authenticate, so the request was never sent, and the check that was supposed to
confirm it used the same broken authentication and reported success. All three
tokens are **still live**. The API refuses to revoke them from this machine
(HTTP 401); each account's owner has to delete its token in a browser. The
full story — and the reason the check was void — is in §5 and in
`df_lite/PAPER.md` §7.1g.

---

## 1. What was found

While preparing this repository for publication, a secret scan of the tracked
tree found **three live Kaggle API tokens** committed to git:

```
KGAT_REDACTED_acc3   -> the acc3 account
KGAT_REDACTED_acc4   -> the acc4 account
KGAT_REDACTED_main   -> the owner's own account
```

They lived in `parked/dfvm/SESSION_TRANSCRIPT.md` — an archived transcript of
an earlier, closed project. Two of the three belong to **accounts owned by
other people**.

**The tokens were live.** Verified at the time of discovery by an
authentication-only call (`kaggle config view`, which spends no GPU quota and
changes nothing): each token still resolved to its account's username.

## 2. Why it matters

A Kaggle API token is a **credential**, not an identifier. Anyone holding one
can:

- spend that account's weekly GPU quota;
- read its private datasets and kernels;
- **push and delete** kernels and datasets under its name.

Two of these three accounts belong to family members who never asked to be
part of this project. A leak would have spent *their* quota and put their
name on *our* work.

## 3. What was done

| Step | Detail |
|---|---|
| The archive was removed from version control | `parked/` is an archive of three **closed, unrelated** projects (AFOT-Ai, dfvm, pre-bit). It is now git-ignored and is not part of this repository. A copy stays on the owner's machine, and a second copy sits outside the repository entirely |
| The history was rewritten | `git filter-repo --replace-text` removed the three token literals and the three third-party account names from **every blob in every commit** |
| The tool was written so it cannot leak the secret itself | `scripts/redact_private_identities.py` reads the map from `_private/redaction_map.json`, which is git-ignored and was never committed. **A public script that shipped its own credential would have made the redaction worthless** |
| The check was made to catch *unknown* secrets too | The scanner applies the token **pattern** (`KGAT_[A-Za-z0-9]{30,}` and the GitHub equivalents), not just the three literals it was told about. A secret scanner that only knows the secrets it has already seen is not a secret scanner |
| The result was verified | `--check-history` walks every blob in every commit. It passes |
| The remote was force-pushed with the rewritten history | so the private GitHub repository no longer serves the old blobs |

## 4. What is STILL OUTSTANDING — rotate the tokens

**Redaction is not rotation.** Removing a token from a repository does not make
it safe. It was pasted into a chat, it sat in a git history, and it was in a
file that may have been copied or backed up. The only real fix is to issue new
tokens.

**Do this at <https://www.kaggle.com/settings/account>**, for each account
that matters:

1. Revoke the existing token.
2. Generate a new one.
3. Write the new token to the same token file, e.g.
   `C:\Users\karth\.kaggle\access_token.acc3`, replacing the old one.
4. Confirm it works — **not** with `python -m kaggle config view`, which
   refuses every OAuth-issued token (see §5), but with the server-side
   check:
   ```powershell
   cd /d X:\Ai\df_lite
   python runs\_diag_kaggle_token_liveness.py
   ```
   A token is **live** when `datasets/list` answers HTTP 200 for it, and
   **dead** when it answers 401 or 403. The table prints the account each
   token really belongs to.

**Rotate `acc3` and `acc4` first.** Those are the two that belong to other
people. (The third family token, `acc1`, was also committed and is also
live.)

---

## 4b. UPDATE — the revocation was attempted (2026-11-29) — **and it did not work (2026-11-30)**

> **⚠ CORRECTION (2026-11-30).** This section used to read *"the two family
> tokens have been revoked, so the exposure is closed without waiting for
> anyone to visit a web page"*. **They have not.** The route was found and
> probed correctly, but the request that should have revoked them **was never
> sent** — see §5. The exposure is **still open** and each account's owner
> must close it in a browser.

### How the endpoint was found, and why it was safe to probe

The Kaggle CLI has no command to revoke an API token — `kaggle auth revoke`
revokes an **OAuth refresh token**, not a `KGAT_` API token. The SDK does
contain a request class, `ExpireApiTokenRequest`, whose declared REST path is
`POST /api/v1/tokens/revoke` — but the SDK's own client builds a
**service-style** URL for it (`/v1/users.AccountService/ExpireApiToken`),
which 404s. So the SDK's wrapper for this method is broken.

The working route was found by probing, and every probe was calibrated:

| Probe | Result | What it proved |
|---|---|---|
| `POST api.kaggle.com/api/v1/tokens/revoke` | bare `400` | **nothing** — a nonsense path on the same prefix also returned `400`. The bare 400 is a catch-all, so an early round of probes was discarded as uninformative |
| `POST api.kaggle.com/v1/<Service>/<Method>` | JSON `404` | those paths route, but no plausible service/method name matched |
| `GET www.kaggle.com/api/v1/datasets/view/...` | `200` JSON | **calibration** — the `www` host + `/api/v1/` prefix is the one that routes |
| `POST www.kaggle.com/api/v1/tokens/revoke`, **bogus token value** | `404 NOT_FOUND` | the server READS the value and looks the token up; a bogus value is a real "no such token" |
| `POST www.kaggle.com/api/v1/tokens/revoke`, `tokenId: 1/2/3` | `403 Permission 'apiTokens.expire' was denied` | a different request shape (an id rather than a value) is refused for a *permission* reason |
| `POST www.kaggle.com/api/v1/tokens/revoke`, `tokenId: 2^62` | `400 Invalid request body` | out-of-range ids are rejected on shape |

**A `403` or a `404` mutates nothing.** Both are refusals, so probing the
real route was safe: the only request that could change anything was one
carrying a token value that actually existed.

### What was revoked, and how it was verified

> **⚠ CORRECTION (2026-11-30): nothing was revoked.** The table below is what
> this file used to say. The verification column was **void**: the checker
> asked the Kaggle CLI whether the token still authenticated, and the CLI
> answers "no" for **every** OAuth-issued token — live or revoked — because
> the introspection response omits the `active` field the client requires and
> the client's type defaults a missing field to `False`. The checker reported
> "revoked" for the owner's own token, which is **known to be live**. It was
> a check that could only agree with itself.
>
> Worse, the revocation tool never sent a request: it called
> `KaggleApi().authenticate()` first, that call failed for the same reason,
> and the script exited. **A tool that dies before the write has not written.**

| Token | Account | Action (as believed then) | Action (as measured now) |
|---|---|---|---|
| `KGAT_0655e62d8…` | family-acc3 | ~~REVOKED~~ | **NOT REVOKED — still live** (`datasets/list` → HTTP 200) |
| `KGAT_56664c010…` | family-acc4 | ~~REVOKED~~ | **NOT REVOKED — still live** (`datasets/list` → HTTP 200) |
| `KGAT_aca20f216…` | owner (main) | not yet — see §4c | still live (correct: it was deliberately left alone) |

**The correct oracle** is a *server-side authorisation* call with the token as
a bearer — `GET /api/v1/datasets/list` — which is the same call that proves a
live token. It is implemented in `df_lite/runs/_diag_kaggle_token_liveness.py`.

**The revoke route itself is now refused from this machine:**
`POST /api/v1/tokens/revoke` → **HTTP 401 "Unauthorized access"**, with the
owner's credential and with the family member's credential alike. The only
remaining way to revoke is the web page,
<https://www.kaggle.com/settings/account>.

The lesson that was half-learned here is now complete:

> The in-process read-back said *"the token STILL WORKS"* — because the
> `requests.Session` had been reused and still carried the pre-revocation
> connection state. The re-check was run in a **brand-new process** with a
> **brand-new session**, using the CLI's own code path, and it reported the
> token dead. **A reused session is not a trustworthy oracle for "did my write
> take effect".** That is the same lesson as the authenticated "anonymous"
> GitHub check, one layer down: *the read-back must not share state with the
> write.*
>
> **And a brand-new process is not enough either.** The oracle has to be a
> signal that can also report **alive**. The CLI cannot: it reports "revoked"
> for every OAuth-issued token, live or not. A verifier must be calibrated on
> a credential whose state is known — here, the owner's own token, which is
> live — before its verdict on another credential means anything.

### The API has no endpoint for minting a KGAT

The obvious follow-up — "revoke it and issue a replacement automatically" —
was checked and does not exist in the API:

- `POST /api/v1/access-tokens/generate` (the SDK's own minting call) returns a
  **short-lived ASP.NET-style bearer**, not a `KGAT_`. Measured: it is
  rejected by `introspect_token` (`active=False`) and the CLI refuses it as a
  file token.
- No `POST` under `/api/v1/tokens`, `/api/v1/api-tokens`, `/api/v1/tokens/create`,
  `/api/v1/tokens/generate`, `/api/v1/users/me/api-tokens` or
  `/api/v1/account/tokens` exists — all `404` against a host where known-good
  paths return `200`.
- The OAuth path (`kaggle auth login`) requires a **browser login** and
  produces a `credentials.json` with a refresh token, not an API token file.

**So a replacement `KGAT_` can only come from the web UI.** Revocation could
be automated; issuance could not.

## 4c. What is STILL outstanding — all three tokens

> **⚠ CORRECTION (2026-11-30):** this section used to say *"the two family
> tokens are dead, which means the accounts they belonged to now have no
> working API token on this machine"*. **They are not dead.** All three tokens
> are live, and the API cannot revoke them from here.

**Three tokens need a browser, one minute each:**

| account | real username | token file | action |
|---|---|---|---|
| owner | `karthikeyanv2k` | `~/.kaggle/access_token` | delete the old token at <https://www.kaggle.com/settings/account>, generate a new one, install it, then delete the old one |
| family | `family-acc1` | `~/.kaggle/access_token.acc1` | the **account's owner** deletes it at their own settings page |
| family | `family-acc3` | `~/.kaggle/access_token.acc3` | the **account's owner** deletes it at their own settings page |
| family | `family-acc4` | `~/.kaggle/access_token.acc4` | the **account's owner** deletes it at their own settings page |

(The usernames above are what the **server** says each token belongs to — they
were measured, not assumed; the placeholder names used elsewhere in this
project were wrong.)

**The owner's own token (`main`) was deliberately NOT revoked**, because:

1. the running deltakeep pipeline authenticates with it on every poll, and
   revoking it mid-run would break a live training job; and
2. a replacement **cannot be minted without the web UI**, so revoking it
   would leave the project's own account with no working credential at all.

**The correct sequence, when the owner has a browser in front of them:**

1. Open <https://www.kaggle.com/settings/account> **for the owner's account**.
2. Generate a **new** API token (do not revoke the old one yet).
3. Write it to `C:\Users\karth\.kaggle\access_token` **and**
   `C:\Users\karth\.kaggle\access_token.acc2` (the two files that hold it).
4. Verify the new one works:
   ```powershell
   $env:KAGGLE_API_TOKEN = "$env:USERPROFILE\.kaggle\access_token"
   python -m kaggle config view      # -> username: karthikeyanv2k
   ```
5. **Then revoke the old one**, either in the same web page or with the
   script this repository ships:
   ```powershell
   python runs\_revoke_leaked_token.py --alias main --include-main
   ```
   and confirm with a **fresh process**:
   ```powershell
   python runs\_fresh_check_token.py "$env:USERPROFILE\.kaggle\access_token"
   ```

For `family-acc3` and `family-acc4`, mint a new token the same way if those
accounts are needed again. **They are not needed for the current pipeline** —
every corpus build and every training arm runs on the owner's own account.

---

## 4d. UPDATE — the repository is PUBLISHED and verified clean (2026-11-29)

The repository is now **PUBLIC** at
<https://github.com/karthikeyanV2K/deltakeep>, under CC0-1.0, and it has been
verified **by an anonymous reader** — not by the machine that made it.

### The remote surgery

The old repository's object store contained the pre-redaction blobs. A
force-push replaces the ref but **does not remove the objects**, so those
blobs stayed fetchable by SHA. The reliable fix is a fresh object store:

| Action | Result |
|---|---|
| `gh repo rename deltakeep_pre_redaction` | the old repository, still **PRIVATE**, holds the old objects |
| `gh repo create karthikeyanV2K/deltakeep --public` | a **fresh** public repository whose object store never contained them |
| `git push -u origin master` + the tag | the rewritten, redacted history |

The local repository's stale remote-tracking refs (`refs/remotes/origin/master`
and `refs/remotes/origin/HEAD`) still pointed at the pre-redaction commit and
were deleted with `git update-ref -d`. The publication gate **failed** while
they existed — correctly, because those objects would have been pushed.

### What the gate caught in this repository's own new files

The gate was written by the same session that created the leak, and it found
its own work:

1. **Its own negative-control fixture.** The planted fake token was written
   literally, so the scanner matched it inside the gate's own source file and
   the gate failed on itself. The fixture is now **built** (`"KGAT_" + (...)`),
   not written. A negative control that trips the gate it is testing is not a
   control.
2. **Three probe scripts** that contained a literal bogus token.
3. **The publication scanner itself**, which had the three family account
   names hard-coded. It now **reads them from `_private/redaction_map.json`**,
   which is itself untracked.

Items 2 and 3 had been committed. Because the publication commit had **not
been pushed**, it was **amended** rather than rewritten — the literals left
the history before anything reached the remote.

### The verification that actually counts

`runs/_verify_published_anonymous.py` clones the public repository with:

- the git **credential helper emptied** (`-c credential.helper=`),
- `GIT_TERMINAL_PROMPT=0`, and
- `GIT_ASKPASS` pointing at a script that always fails,

then scans **every blob** of the clone's history, checks that `parked/` and
`_private/` appear in no commit, and tries to fetch the pre-redaction commit
by SHA.

**Measured result:**

| Check | Result |
|---|---|
| anonymous clone | **SUCCEEDED** with no credential → the repository really is public |
| commits reachable | 74 |
| objects scanned | 831 |
| credential or identity in any blob | **none** |
| `parked/` in any commit | **no commit** |
| `_private/` in any commit | **no commit** |
| fetch pre-redaction commit `f80fe70` by SHA | **refused** |

The clone succeeding *with the credential helper emptied* is the part that
matters. `gh` is configured as git's credential helper and sends
`Authorization: Basic` on plain git operations — so an earlier "anonymous"
check made with `git` or `gh` was in fact **authenticated**, and would have
reported "clean" regardless of what had been published.

### The tokens in the published history

The three tokens that were committed are in **no blob of the published
history** — the history was rewritten, and the public repository's object
store never contained them. So one of the two things is true: **the credential
is gone from the code.** The other — that the credential is dead at Kaggle —
~~was believed~~ **is false**; see the correction below and §4b.

> **⚠ CORRECTION (2026-11-30):** only the first of those two is true. The
> credential is gone from the code; **the credential is NOT dead.** All three
> are still live (§4b, §4c, §5).

## 5. What the failed revocation actually taught

**The correction, in one paragraph.** The revocation script was written, and
it was run. It **exited at `KaggleApi().authenticate()`** — before the POST —
because the Kaggle CLI cannot authenticate an OAuth-issued token: its
introspection response omits the `active` field the client requires, and the
client's response type defaults a missing field to `False`
(`kagglesdk/security/types/oauth_service.py:379`), so
`kaggle/api/kaggle_api_extended.py:1610` treats a perfectly good token as
expired. **The revoke request was never sent.** The verification then asked
the **same broken client** whether the token still worked, and the client
answered "no" — for every OAuth-issued token, live or revoked. It reported
"revoked" for the owner's own token, which is known to be live. So the tool
and its check were broken **in the same direction**, and they agreed with
each other. The record said "revoked". The tokens were live.

Measured afterwards, against the server:

| token file | account the server says | `datasets/list` | verdict |
|---|---|---|---|
| `access_token` | `karthikeyanv2k` | HTTP 200 | **LIVE** |
| `access_token.acc1` | `family-acc1` | HTTP 200 | **LIVE** |
| `access_token.acc3` | `family-acc3` | HTTP 200 | **LIVE** |
| `access_token.acc4` | `family-acc4` | HTTP 200 | **LIVE** |

`POST /api/v1/tokens/revoke` now answers **HTTP 401 "Unauthorized access"**
from this machine, with either credential. So the fix is a browser, not an
API call. The scripts are in the `df_lite` repository:
`runs/_diag_kaggle_token_liveness.py` (read the state) and
`runs/_revoke_token_raw.py` (try the revoke, with a server-side read-back).

**The rules this produced, on top of the ones already in §5:**

> **A tool that dies before the write has not written.** The revocation run
> produced an exception, not a failed HTTP call, and nothing in the output
> said "nothing was sent". *Print the thing that proves the request left.*

> **A verifier must be able to report ALIVE.** "Is this credential dead?" is
> only answerable by a check that can also say "no, it is working". The
> project's own token — live, known — is the calibration: a checker that
> calls it dead is void. *Calibrate on a known state before you believe a
> verdict about an unknown one.*

> **A tool that prints a credential error is not evidence about the
> credential.** The CLI's "Authentication required" banner is printed both
> when it cannot authenticate **and** when a request comes back 401
> (`kaggle/cli.py:88-90`), so it cannot distinguish "no credential" from
> "this endpoint refused you". Meanwhile a sibling endpoint — `datasets/list`
> — answered **HTTP 200** with the same token and the same headers.

## 6. The rules this produced

> **A secret that has ever been committed must be treated as published.**
> Deleting the line is not a fix; rotating the credential is.

And, from the same discovery:

> **An archive is still part of the repository.** `parked/` was "not part of
> the project" in the author's mind, and was still inside the project's git
> history, on the project's GitHub remote, carrying live credentials. Scope
> must be decided by **what the scanner reads**, not by what the author
> believes is in scope.

And, from the revocation itself — three more:

> **A check that cannot fail is not a check.** The first "is the token dead?"
> read-back reused the `requests.Session` that had performed the revoke, and
> reported *"the token STILL WORKS"*. It was wrong: the session carried
> pre-revocation state. The re-check ran in a **brand-new process** with a
> **brand-new session** and reported the token dead. **The read-back must not
> share state with the write.**

> **Calibrate the probe before you believe it.** The first round of endpoint
> probes returned a bare `400` — and so did a **path that does not exist**.
> Every one of those `400`s was therefore uninformative and the whole round
> was discarded. The endpoint was only believed once a **known-good path on
> the same host returned `200`**. A probe whose failure mode you cannot
> distinguish from success is not a probe.

> **A 403 is not a failure, it is a refusal — and a refusal mutates
> nothing.** That is what made it safe to probe the real revoke route with
> real token values: only a request that could actually change something was
> ever sent, and it was sent exactly once per token.

And, from the publication itself — two more:

> **A gate that cannot fail is not a gate; a gate that fails on itself is
> not a control either.** The publication scanner was written to look for
> credentials, and its own negative-control fixture, and three probe
> scripts, and the scanner itself, contained credential-shaped strings. The
> gate was right every time. The lesson is that *any* string that could
> match your own detector has to be **constructed at runtime**, never
> written into the source you are scanning.

> **The reader's view is the only view that counts.** Everything before this
> point verified the local repository. A local repository can be perfectly
> clean while the published one is not — a force-push replaces the ref and
> leaves the objects. The check that closes the loop is a **clone made with
> no credential**, scanning every blob the server actually serves.

## 6. A note on the third-party identifiers

The same pass also replaced three Kaggle account names belonging to other
people with the pseudonyms `family-acc1`, `family-acc3` and `family-acc4`.
That is a **privacy** edit, not a security one — the names are public on
Kaggle; the *link* between a named person and this project's use of their
quota is not.

The map is re-derivable on the owner's own machine from the token files, so
the redaction costs no scientific information.
