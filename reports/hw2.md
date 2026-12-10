# HW2 — Git Branching with Gitflow

## Task

1. Create a long-lived `develop` branch from `main`.
2. Develop at least two features in `feature/*` branches and merge them into
   `develop` only through pull requests.
3. Prepare a release in a `release/*` branch, merge it into `main` and
   `develop`, and tag it with an annotated `vX.Y.Z` tag.
4. Fix a bug in the released version in a `hotfix/*` branch, merge it into
   `main` and `develop`, and tag the new version.
5. Document the result.

Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
`feat:`, `fix:`, `test:`, `docs:`, `chore:`.

## Branching model

| Branch | Purpose | Created from | Merged into |
|---|---|---|---|
| `main` | released versions only, every merge is tagged | — | — |
| `develop` | integration of finished features | `main` | `main` through `release/*` |
| `feature/<name>` | one piece of functionality | `develop` | `develop` through a PR |
| `release/<version>` | version bump and release notes, no new features | `develop` | `main` (PR) and `develop` |
| `hotfix/<version>` | urgent fix of a released version | `main` | `main` (PR) and `develop` |

Pull requests are merged with a merge commit, not squashed, so the history of
each branch stays visible in the graph. Feature branches are kept after merging
so the work remains easy to inspect.

## What was done

The features are the first building blocks of the virtual HTE lab.

| Step | Branch | Pull request | Tag | What it adds |
|---|---|---|---|---|
| 1 | `main` | — | `v0.1.0` | HW1 state: project setup and the campaign metric |
| 2 | `feature/reagent-catalog` | [#1](https://github.com/Gleb-Bondarenko/MLOps/pull/1) → `develop` | — | catalog of the 45 reagents of the screen with SMILES |
| 3 | `feature/reaction-space` | [#2](https://github.com/Gleb-Bondarenko/MLOps/pull/2) → `develop` | — | all 4,140 reagent combinations with stable indices |
| 4 | `release/0.2.0` | [#3](https://github.com/Gleb-Bondarenko/MLOps/pull/3) → `main` | `v0.2.0` | version bump, README update |
| 5 | `hotfix/0.2.1` | [#4](https://github.com/Gleb-Bondarenko/MLOps/pull/4) → `main` | `v0.2.1` | reagent names match regardless of case and whitespace |
| 6 | `feature/fetch-reagents-script` | [#5](https://github.com/Gleb-Bondarenko/MLOps/pull/5) → `develop` | — | script that rebuilds the catalog from the original data; LF line endings for all text files |
| 7 | `release/0.3.0` | [#6](https://github.com/Gleb-Bondarenko/MLOps/pull/6) → `main` | `v0.3.0` | this report |

After each release and hotfix was merged into `main`, the same branch was merged
into `develop` locally with `git merge --no-ff`, so both branches contain the
change.

### The hotfix

The released catalog looked reagents up by exact name, so `"xphos"` or
`"XPhos "` raised `KeyError` although the ligand exists. The future inference
service will receive names typed by people, so this is a real defect of the
released version. The fix compares names after collapsing whitespace and
ignoring letter case; the reaction space looks reagents up through the catalog
and needed no change. Three tests cover the fix.

## Commit graph

State after the hotfix was merged into `develop`:

```text
*   14e54d9 (HEAD -> develop, origin/develop) Merge branch 'hotfix/0.2.1' into develop
|\
* | e1bbcb3 chore(release): bump version to 0.2.0
* |   741c6d2 Merge branch 'release/0.2.0' into develop
|\ \
| | | *   b51b415 (tag: v0.2.1, origin/main, main) Merge pull request #4 from Gleb-Bondarenko/hotfix/0.2.1
| | | |\
| | | |/
| | |/|
| | * | 58944e1 (origin/hotfix/0.2.1, hotfix/0.2.1) chore(release): bump version to 0.2.1
| | * | 9510784 fix: match reagent names regardless of case and whitespace
| | |/
| | *   d759649 (tag: v0.2.0) Merge pull request #3 from Gleb-Bondarenko/release/0.2.0
| | |\
| | |/
| |/|
| * | bcd4f65 (origin/release/0.2.0, release/0.2.0) docs: list new modules in README
| * | da933f9 chore(release): bump version to 0.2.0
|/ /
* |   be1b450 Merge pull request #2 from Gleb-Bondarenko/feature/reaction-space
|\ \
| * | 57fc555 (origin/feature/reaction-space, feature/reaction-space) test: cover reaction space
| * | ae33351 feat: add reaction space with stable indices
|/ /
* |   715f981 Merge pull request #1 from Gleb-Bondarenko/feature/reagent-catalog
|\ \
| |/
|/|
| * 9147d06 (origin/feature/reagent-catalog, feature/reagent-catalog) test: cover reagent catalog
| * 78669a9 feat: add reagent catalog of the Buchwald-Hartwig screen
|/
* 0396e05 (tag: v0.1.0) docs: describe the final project and add HW1 report
* fc96155 test: cover campaign metric and CLI
* 17180b3 feat: add top-fraction recall metric for campaigns
* 9517b15 chore: initialise hte-lab project with uv
* 5340032 chore: remove placeholder hw1 project
* 22feeb9 Add homework 1 and repository documentation
```

## Problems met and what they taught

**Stale branches.** A first attempt at this homework created `develop` and
`feature/add-poh` while `main` still held the placeholder project. When the
work restarted, `git switch -c develop` failed because the branch already
existed, and the next command created the new feature branch from the stale
`develop`. The stale branches were deleted locally and on GitHub
(`git branch -D`, `git push origin --delete`) and `develop` was recreated from
`main`. Lesson: check `git branch -a` before creating long-lived branches and
stop at the first error instead of running the rest of a command sequence.

**Version bump without the lock file.** The release commit `da933f9` changed
the version in `pyproject.toml` but not in `uv.lock`, so the `v0.2.0` tag
carries a lock file that still says `0.1.0`. The next `uv run` on `develop`
updated the lock file, which was committed as `e1bbcb3`. The hotfix changed
the same line to `0.2.1`, and merging the hotfix into `develop` stopped with a
conflict in `uv.lock`. The conflict was resolved by taking the hotfix version
(`git checkout --theirs uv.lock`) and regenerating the file with `uv lock`;
lock files are generated, so they are never edited by hand. Lesson: run
`uv lock` before committing a version bump. Extra task adds `uv lock --check` to CI,
which fails when the lock file is out of date.

**A file left out of a commit.** The catalog fetch script stayed untracked when
the reagent catalog was committed. It was delivered later in its own feature
branch (step 6). Lesson: read `git status` before every commit.

**Line endings.** Git for Windows checks text files out with CRLF line
endings, while the fetch script writes LF. After the script rebuilt the
catalog, `git status` reported the CSV as modified, although
`git diff --ignore-cr-at-eol` showed no change in content. A `.gitattributes`
file with `* text=auto eol=lf` now stores and checks out every text file with
LF on every OS, so Windows, Linux containers and CI see identical files.

## How to check

```bash
git log --graph --oneline --decorate --all
git tag -n
git branch -a
gh pr list --state merged
```