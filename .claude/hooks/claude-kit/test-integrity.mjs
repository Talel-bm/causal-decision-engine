#!/usr/bin/env node
// claude-kit test-integrity check (CLI). It is used by /verify and by CI.
//
//   node .claude/hooks/claude-kit/test-integrity.mjs [--base <ref>]
//
// It compares the working tree with the merge-base of <ref> (default: baseBranch from gates.json,
// then main/master) and fails (exit 1) when tests were weakened:
//   - deleted test files
//   - net decrease in assertions
//   - added skip/only/xfail markers
//   - changed snapshot files
// Exit 0 means clean. In CI, a human can override it with the PR label "test-change-approved".
import { loadGates, isGitRepo, analyzeChanges, formatFindings } from './lib.mjs';

const dir = process.cwd();
const i = process.argv.indexOf('--base');
const base = i > -1 ? process.argv[i + 1] : undefined;

if (!isGitRepo(dir)) {
  console.error('test-integrity: not a git repository.');
  process.exit(2);
}
let cfg = null;
try { cfg = loadGates(dir); } catch { /* defaults */ }
const a = analyzeChanges(dir, cfg, base);
console.log(`test-integrity: compared with ${a.base.ref} (${a.base.sha.slice(0, 8)}); assertions removed ${a.removedAsserts}, added ${a.addedAsserts}.`);
if (!a.findings.length) {
  console.log('test-integrity: OK, no tests were weakened.');
  process.exit(0);
}
console.log(`test-integrity: ${a.findings.length} finding(s):\n${formatFindings(a.findings, 50)}`);
console.log('\nA human must review these test changes. If they are intended, say so in the PR and add the label "test-change-approved".');
process.exit(1);
