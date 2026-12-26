# Research development and local files

Use one existing checkout on `development`. Its merge parents are the post-submission Canopus study and the 17 December research checkpoint. All 14 `research/*` branches and the two post-submission fixes present at consolidation are ancestors. The nine post-submission study packages retain their Canopus contents. Earlier standalone Python modules include renames. The helper reports possible old imports in the local notebook and leaves that notebook unchanged.

## Local backup and cleanup

From the repository root with Python 3.11 or later on WSL, use your original sibling backup directory. This command previews the checks without changing any file.

```bash
python -B tools/research_housekeeping.py --previous-backup "$PREVIOUS_BACKUP"
```

Add `--apply` to create a new private backup beside the checkout. Add `--retire-redundant` as well to move a demonstrably redundant older submission folder into that backup. Keep the path printed at the end. Avoid editing the files while the backup runs.

- The backup includes a verified Git bundle of all local refs, a verified copy of the earlier parked files, ordinary untracked files visible to Git, and the private root notebook and both submission directories, including hidden files within them. Other ignored files, credentials outside these paths, and edits in other checkouts are outside its scope. Only use a local, unshared drive with sufficient space. The backup contains private material.
- `inventory.json` lists sizes, SHA-256 hashes, earlier-versus-current file comparisons, possible notebook references and any local research branch tips with commits outside development. A `COMPLETE` marker indicates the backup finished. Never commit the backup.
- The older directory must have an earlier modification time, no later newest file or conflicting creation date, and the surviving directory must contain a non-empty file. Every old file and directory must exist at the same relative path in the newer tree, with identical file contents. If eligible, the original directory moves intact into `files/` in the backup. Otherwise both stay in the checkout. A renamed file counts as unique. Dates alone cannot establish dissertation quality.
- A symlink, mount, nested repository or unusual file in the compared trees stops cleanup. Tracked private paths, edits to tracked files, or backup errors also stop it. Resolve any reported issue before retrying. Existing branches and parked files are retained.
- The helper updates local Git exclusions for the three private paths across branch switches, in addition to the development branch’s ignore rules. An explicit force-add can bypass ignore rules. The helper performs no stage, commit, push, or network action.

To restore a retired folder, set `BACKUP` to the verified backup directory and `NAME` to the exact retired folder. Only restore to a missing destination.

```bash
case "$NAME" in
    submission|submission-merged)
        test -f "$BACKUP/COMPLETE" && test ! -e "$NAME" && test ! -L "$NAME" &&
        cp -aT -- "$BACKUP/files/$NAME" "$NAME"
        ;;
esac
```

## Checks

```bash
python -B -m unittest tools.test_research_housekeeping -v
git branch -r --no-merged HEAD --list 'origin/research/*' 'origin/fix/post-submission-*'
git check-ignore -v main.ipynb submission/example submission-merged/example
git ls-files -- main.ipynb submission submission-merged
```

The branch check and final file listing should be empty after a successful integration. If the branch check lists a new tip, inspect it before integrating. Keep historical source branches and their approved experiment revisions available for replay.
