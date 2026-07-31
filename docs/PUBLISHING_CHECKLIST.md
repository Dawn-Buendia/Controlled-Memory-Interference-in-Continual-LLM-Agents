# Publishing checklist

- [x] Build a source whitelist instead of publishing the internal snapshot.
- [x] Exclude MemoryArena source and Travel per-sample derivatives.
- [x] Exclude original and transformed dataset records from the repository.
- [x] Include a unified source-to-CMI reconstruction entry point.
- [x] Include upstream source links, license texts, and modification notices.
- [x] Exclude API keys, local paths, caches, weights, pickles, and raw logs.
- [x] Include aggregate paper tables and paired bootstrap intervals.
- [x] Add an offline release auditor and SHA-256 manifest.
- [x] Syntax-test the source acquisition and CMI reconstruction entry points.
- [ ] Confirm the final project name and copyright holder.
- [ ] Add `CITATION.cff` with the submitted paper metadata.
- [ ] Add the public repository URL to the README.
- [ ] Run the documented environment setup on a clean target-server directory.
- [ ] Pin and record the four upstream dataset revisions used for the first
      public reconstruction report.
- [ ] Create a version tag and archive it with Zenodo after public release.
- [ ] Request MemoryArena license clarification before releasing Travel-CMI.
