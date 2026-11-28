# SECURITY.md — a live credential was committed to this repository

**Date discovered:** 2026-11-29
**Severity at the time of discovery:** high
**Status:** the credential has been removed from the repository; **it has not
been rotated, and rotation is the part that is still outstanding.**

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
4. Confirm it works:
   ```powershell
   $env:KAGGLE_API_TOKEN = "$env:USERPROFILE\.kaggle\access_token.acc3"
   python -m kaggle config view      # -> username: family-acc3
   ```

**Rotate `acc3` and `acc4` first.** Those are the two that belong to other
people.

## 5. The rule this produced

> **A secret that has ever been committed must be treated as published.**
> Deleting the line is not a fix; rotating the credential is.

And, from the same discovery:

> **An archive is still part of the repository.** `parked/` was "not part of
> the project" in the author's mind, and was still inside the project's git
> history, on the project's GitHub remote, carrying live credentials. Scope
> must be decided by **what the scanner reads**, not by what the author
> believes is in scope.

## 6. A note on the third-party identifiers

The same pass also replaced three Kaggle account names belonging to other
people with the pseudonyms `family-acc1`, `family-acc3` and `family-acc4`.
That is a **privacy** edit, not a security one — the names are public on
Kaggle; the *link* between a named person and this project's use of their
quota is not.

The map is re-derivable on the owner's own machine from the token files, so
the redaction costs no scientific information.
